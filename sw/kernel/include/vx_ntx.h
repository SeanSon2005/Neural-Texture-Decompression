// Kernel intrinsics for the NTX request buffer (SimX only, TEX builds).
// Encoding: CUSTOM1 funct3=2, R-type, funct7 = op.
//
//   vx_ntx_pop(row)   dequeue a tile of up to NUM_THREADS requests for this warp and return,
//                     per lane, the header of tile row `row`. Blocks until a tile is ready
//                     or the request stream has ended (every lane then sees NTX_END).
//   vx_ntx_get(row)   header of row `row` of the warp's current tile (no side effect).
//   vx_ntx_done()     mark every request of the current tile complete (latency timestamp).
//
// Header: bit 31 valid row, bit 30 end of stream, bits 23:0 request index.

#pragma once

#include <vx_intrinsics.h>

#define NTX_VALID 0x80000000u
#define NTX_END   0x40000000u
#define NTX_INDEX 0x00ffffffu

namespace vortex {
namespace ntx {

inline unsigned vx_ntx_pop(unsigned row) {
  unsigned hdr;
  __asm__ volatile (".insn r %1, 2, 0, %0, %2, x0" : "=r"(hdr) : "i"(RISCV_CUSTOM1), "r"(row) : "memory");
  return hdr;
}

inline unsigned vx_ntx_get(unsigned row) {
  unsigned hdr;
  __asm__ volatile (".insn r %1, 2, 1, %0, %2, x0" : "=r"(hdr) : "i"(RISCV_CUSTOM1), "r"(row) : "memory");
  return hdr;
}

inline unsigned vx_ntx_done() {
  unsigned n;
  __asm__ volatile (".insn r %1, 2, 2, %0, x0, x0" : "=r"(n) : "i"(RISCV_CUSTOM1) : "memory");
  return n;
}

} // namespace ntx
} // namespace vortex
