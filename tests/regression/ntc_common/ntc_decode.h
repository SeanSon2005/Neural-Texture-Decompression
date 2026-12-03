// Device-side neural texture decoders shared by ntc_scalar, ntc_tcu and ntc_batch.
// Both use the same feature lookup (8 vx_tex per request from the per-stage atlases);
// they differ only in how the 32 -> H -> H -> 8 MLP is mapped.
//
// Tensor path, fragment layout (NT = 8, from wmma_context): lane l, register r = m*4 + q holds
//   A: row l/2 + 4m, K word (l&1) + 2q          (4 int8 features = one TEX word)
//   C: row l/2 + 4m, column (l&1) + 2q          (one int32)
// Rows match, columns do not: a lane holds every other output column, but the next
// layer's A wants 4 consecutive inputs per register. The host stores each layer's output
// rows permuted within groups of 8 (physical column p computes neuron 4*(p&1) + (p>>1)),
// so register (m, j) of N-tile t holds neuron 8t + 4*(l&1) + j: exactly byte j of A
// register (m, t%4) in K-tile t/4. Requantize + repack is therefore lane-local, with no
// shared-memory round trip between layers.

#pragma once

#include <vx_graphics.h>
#include <vx_intrinsics.h>
#include "ntc_common.h"

#define NTC_MAX_HIDDEN 64

// ---------------------------------------------------------------- scalar

// y[n] = requant(b[n] + sum_k W[n][k] * x[k]) for n < out.
static inline __attribute__((always_inline))
void ntc_dense(const int32_t* x, uint32_t in, int32_t* y, uint32_t out,
               const uint8_t* blob, const ntc_layer_t& L, int32_t hi) {
  auto w = reinterpret_cast<const int8_t*>(blob + L.w_off);
  auto b = reinterpret_cast<const int32_t*>(blob + L.b_off);
  for (uint32_t n = 0; n < out; ++n) {
    const int8_t* row = w + n * L.ldm;
    int32_t acc = b[n];
    for (uint32_t k = 0; k < in; ++k) acc += (int32_t)row[k] * x[k];
    y[n] = (int32_t)ntc_requant(acc, L.shift, hi);
  }
}

// Decode request i on this lane and store its 8 channels.
static inline __attribute__((always_inline))
void ntc_decode_scalar(const kernel_arg_t* arg, uint32_t i) {
  auto req    = reinterpret_cast<const uint32_t*>(arg->req_addr) + 3 * i;
  auto origin = reinterpret_cast<const uint32_t*>(arg->mat_addr);
  auto table  = reinterpret_cast<const ntc_layer_t*>(arg->layer_addr);
  auto blob   = reinterpret_cast<const uint8_t*>(arg->wt_addr);
  auto out    = reinterpret_cast<uint32_t*>(arg->out_addr);

  uint32_t material = req[0];
  uint32_t ua, va;
  ntc_atlas_uv(arg, origin, material, req[1], req[2], &ua, &va);

  // word = stage * 4 + mip; the stage is an immediate in the instruction.
  uint32_t words[NTC_WORDS];
  words[0] = vortex::graphics::vx_tex(0, ua, va, 0);
  words[1] = vortex::graphics::vx_tex(0, ua, va, 1);
  words[2] = vortex::graphics::vx_tex(0, ua, va, 2);
  words[3] = vortex::graphics::vx_tex(0, ua, va, 3);
  words[4] = vortex::graphics::vx_tex(1, ua, va, 0);
  words[5] = vortex::graphics::vx_tex(1, ua, va, 1);
  words[6] = vortex::graphics::vx_tex(1, ua, va, 2);
  words[7] = vortex::graphics::vx_tex(1, ua, va, 3);

  int32_t x[NTC_FEATS];
  for (uint32_t k = 0; k < NTC_FEATS; ++k)
    x[k] = (int32_t)((words[k >> 2] >> (8 * (k & 3))) & 0xff) - 128;

  const ntc_layer_t* L = table + material * NTC_LAYERS;
  uint32_t H = arg->hidden;
  int32_t h1[NTC_MAX_HIDDEN], h2[NTC_MAX_HIDDEN], y[NTC_CHANNELS];
  ntc_dense(x,  NTC_FEATS, h1, H, blob, L[0], 127);
  ntc_dense(h1, H,         h2, H, blob, L[1], 127);
  ntc_dense(h2, H,         y,  NTC_CHANNELS, blob, L[2], 255);

  out[2 * i]     = y[0] | (y[1] << 8) | (y[2] << 16) | ((uint32_t)y[3] << 24);
  out[2 * i + 1] = y[4] | (y[5] << 8) | (y[6] << 16) | ((uint32_t)y[7] << 24);
}

// ---------------------------------------------------------------- tensor

#ifdef VX_CFG_EXT_TCU_ENABLE
#include <vx_tensor.h>

namespace ntc_tcu {

namespace vt = vortex::tensor;
using ctx = vt::wmma_context<VX_CFG_NUM_THREADS, vt::int8, vt::int32>;
using cfg = vt::wmma_config_t<VX_CFG_NUM_THREADS, vt::fp32, vt::fp32>;
using vt::detail::unroll_for;

static_assert(ctx::tileM == NTC_TILE_M && ctx::tileN == 8 && ctx::tileK == NTC_FEATS,
              "decoder assumes NUM_THREADS=8 (an 8x8x32 int8 tile)");
static_assert(cfg::tcM == 4 && cfg::tcN == 2 && cfg::tcK == 2 && cfg::m_steps == 2 &&
              cfg::n_steps == 4 && cfg::k_steps == 4 && cfg::a_sub_blocks == 1 &&
              ctx::fragment_a::NR == 8 && ctx::fragment_acc::NR == 8,
              "lane-local repack assumes the NT=8 fragment layout");

// Tile row held by this lane's register block m (0 or 1).
static inline __attribute__((always_inline)) uint32_t lane_row(uint32_t lane, uint32_t m) {
  return lane / cfg::tcK + m * cfg::tcM;
}

static inline __attribute__((always_inline)) float as_f(uint32_t x) { return __builtin_bit_cast(float, x); }
static inline __attribute__((always_inline)) int32_t as_i(float x) { return __builtin_bit_cast(int32_t, x); }

// acc = bias (same for every row) + A x W^T over KT K-tiles, for N-tile t.
template <uint32_t KT>
static inline __attribute__((always_inline))
void tile_mma(ctx::fragment_acc& c, const ctx::fragment_a (&a)[KT],
              const int8_t* W, const int32_t* bias, uint32_t ldm, uint32_t t) {
  ctx::load_matrix_sync(c, bias + 8 * t, 0);   // ldm 0 broadcasts the bias row
  unroll_for<KT>([&](auto kt) {
    ctx::fragment_b b;
    ctx::load_matrix_sync<vt::col_major>(b, W + 8 * t * ldm + 32 * kt, ldm);
    ctx::mma_sync(c, a[kt], b, c);
  });
}

// Requantize accumulator row-block m (4 int32) into one packed word.
static inline __attribute__((always_inline))
uint32_t pack_row(const ctx::fragment_acc& c, uint32_t m, uint32_t shift, int32_t hi) {
  uint32_t w = 0;
  unroll_for<cfg::n_steps>([&](auto j) {
    w |= ntc_requant(as_i(c.data[m * cfg::n_steps + j]), shift, hi) << (8 * j);
  });
  return w;
}

// Hidden layer: KT input K-tiles -> H/8 output N-tiles, written as the next layer's A.
template <uint32_t KT, uint32_t NT>
static inline __attribute__((always_inline))
void hidden_layer(const ctx::fragment_a (&a)[KT], ctx::fragment_a (&next)[(NT + 3) / 4],
                  const uint8_t* blob, const ntc_layer_t& L) {
  auto W = reinterpret_cast<const int8_t*>(blob + L.w_off);
  auto B = reinterpret_cast<const int32_t*>(blob + L.b_off);
  unroll_for<(NT + 3) / 4>([&](auto f) { ctx::fill_fragment(next[f], 0); });  // K padding
  unroll_for<NT>([&](auto t) {
    ctx::fragment_acc c;
    tile_mma<KT>(c, a, W, B, L.ldm, t);
    unroll_for<cfg::m_steps>([&](auto m) {
      next[t / 4].data[m * cfg::k_steps + t % 4] = as_f(pack_row(c, m, L.shift, 127));
    });
  });
}

// Decode one tile of same-material requests. This lane holds tile rows lane_row(lane, m):
// rid[m] is that row's request (a padding row repeats a real one so its TEX lookups stay
// in range) and store[m] says whether to write its result.
template <uint32_t H>
static inline __attribute__((always_inline))
void decode_tile(const kernel_arg_t* arg, uint32_t material, const uint32_t (&rid)[2],
                 const bool (&store)[2], uint32_t lane) {
  constexpr uint32_t KT = (H + 31) / 32;   // K-tiles of a hidden-layer input
  constexpr uint32_t NT = H / 8;           // N-tiles of a hidden-layer output
  auto req    = reinterpret_cast<const uint32_t*>(arg->req_addr);
  auto origin = reinterpret_cast<const uint32_t*>(arg->mat_addr);
  auto blob   = reinterpret_cast<const uint8_t*>(arg->wt_addr);
  auto out    = reinterpret_cast<uint32_t*>(arg->out_addr);
  auto L = reinterpret_cast<const ntc_layer_t*>(arg->layer_addr) + material * NTC_LAYERS;

  uint32_t ua[cfg::m_steps], va[cfg::m_steps];
  unroll_for<cfg::m_steps>([&](auto m) {
    ntc_atlas_uv(arg, origin, material, req[3 * rid[m] + 1], req[3 * rid[m] + 2], &ua[m], &va[m]);
  });

  // Layer-1 A straight from TEX: register r holds TEX word (l&1) + 2*(r%4) of row m = r/4.
  // The stage (word >> 2) depends only on r, so it stays an immediate.
  ctx::fragment_a x[1];
  unroll_for<ctx::fragment_a::NR>([&](auto r) {
    constexpr uint32_t m       = r / cfg::k_steps;
    constexpr uint32_t block_k = r % cfg::k_steps;
    constexpr uint32_t stage   = block_k >> 1;
    uint32_t mip = (lane % cfg::tcK + block_k * cfg::tcK) & 3;
    uint32_t texel = vortex::graphics::vx_tex(stage, ua[m], va[m], mip);
    x[0].data[r] = as_f(texel ^ 0x80808080u);   // u8 -> i8 (byte - 128)
  });

  ctx::fragment_a h1[KT], h2[KT];
  hidden_layer<1, NT>(x, h1, blob, L[0]);
  hidden_layer<KT, NT>(h1, h2, blob, L[1]);

  // Output layer: one N-tile; register (m, j) = channel 4*(l&1) + j of row m.
  ctx::fragment_acc c;
  tile_mma<KT>(c, h2, reinterpret_cast<const int8_t*>(blob + L[2].w_off),
               reinterpret_cast<const int32_t*>(blob + L[2].b_off), L[2].ldm, 0);
  unroll_for<cfg::m_steps>([&](auto m) {
    uint32_t w = pack_row(c, m, L[2].shift, 255);
    if (store[m])
      out[2 * rid[m] + (lane & 1)] = w;
  });
}

static inline __attribute__((always_inline))
void decode_tile_any(const kernel_arg_t* arg, uint32_t material, const uint32_t (&rid)[2],
                     const bool (&store)[2], uint32_t lane) {
  switch (arg->hidden) {
  case 16: decode_tile<16>(arg, material, rid, store, lane); break;
  case 32: decode_tile<32>(arg, material, rid, store, lane); break;
  case 64: decode_tile<64>(arg, material, rid, store, lane); break;
  default: break;
  }
}

} // namespace ntc_tcu
#endif
