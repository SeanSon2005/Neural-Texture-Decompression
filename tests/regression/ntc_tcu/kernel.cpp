// Tensor neural texture decoder: one warp decodes one host-formed tile of up to 8
// same-material requests with int8 WMMA. The decoder itself is in ntc_common/ntc_decode.h.

#include <vx_spawn2.h>
#include "ntc_decode.h"

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto tile = reinterpret_cast<const ntc_tile_t*>(arg->tile_addr) + blockIdx.x;
  uint32_t lane = vx_thread_id();
  uint32_t rid[2];
  bool store[2];
  for (uint32_t m = 0; m < 2; ++m) {
    uint32_t row = ntc_tcu::lane_row(lane, m);
    rid[m] = tile->rows[row];
    store[m] = row < tile->count;
  }
  ntc_tcu::decode_tile_any(arg, tile->material, rid, store, lane);
}
