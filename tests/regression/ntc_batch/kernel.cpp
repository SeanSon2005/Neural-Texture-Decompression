// Decoder warps fed by the NTX request buffer: pop a tile -> decode -> done, until the
// buffer reports the end of the request stream. The decoders are the Phase 2 ones
// (ntc_common/ntc_decode.h); only where a tile's requests come from changes.

#include <vx_spawn2.h>
#include <vx_ntx.h>
#include "ntc_decode.h"

using namespace vortex::ntx;

static void scalar_loop(const kernel_arg_t* arg, uint32_t lane) {
  for (;;) {
    uint32_t h = vx_ntx_pop(lane);           // lane l takes tile row l, any material
    if (h & NTX_END)
      break;
    if (h & NTX_VALID)
      ntc_decode_scalar(arg, h & NTX_INDEX);
    vx_ntx_done();
  }
}

static void tcu_loop(const kernel_arg_t* arg, uint32_t lane) {
  auto req = reinterpret_cast<const uint32_t*>(arg->req_addr);
  for (;;) {
    uint32_t h0 = vx_ntx_pop(ntc_tcu::lane_row(lane, 0));
    if (h0 & NTX_END)
      break;
    uint32_t h1 = vx_ntx_get(ntc_tcu::lane_row(lane, 1));
    uint32_t first = vx_ntx_get(0) & NTX_INDEX;   // row 0 is always valid
    uint32_t rid[2] = {(h0 & NTX_VALID) ? (h0 & NTX_INDEX) : first,
                       (h1 & NTX_VALID) ? (h1 & NTX_INDEX) : first};
    bool store[2] = {(h0 & NTX_VALID) != 0, (h1 & NTX_VALID) != 0};
    ntc_tcu::decode_tile_any(arg, req[3 * first], rid, store, lane);
    vx_ntx_done();
  }
}

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  uint32_t lane = vx_thread_id();
  if (arg->mode == NTC_MODE_TCU)
    tcu_loop(arg, lane);
  else
    scalar_loop(arg, lane);
}
