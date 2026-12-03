// Process-wide counters for the neural-texture (NTX) experiments. Header-only so the
// LSU, memory and TCU models can bump them in any build; they stay zero unless the
// NTX request buffer is in use.
//
// Weight traffic is counted at two levels, inside the address window the host names
// in NTX_WEIGHT_WINDOW ("lo:hi", device byte addresses, hex or decimal):
//   lsu_weight_bytes   bytes the LSU loads from the window (what the kernel asks for)
//   dram_weight_bytes  bytes of cache-line fills read from DRAM in the window
//                      (what reaches memory past the caches; L2/L3 are off by default)

#pragma once

#include <cstdint>
#include <cstdlib>
#include <string>

namespace vortex {

struct NtxStats {
  uint64_t tcu_wmma_uops     = 0;   // WMMA uops retired by the TCU
  uint64_t lsu_weight_bytes  = 0;
  uint64_t dram_weight_bytes = 0;

  bool     window_loaded = false;
  uint64_t win_lo = 0, win_hi = 0;

  bool in_window(uint64_t addr) {
    if (!window_loaded) {
      window_loaded = true;
      if (const char* s = std::getenv("NTX_WEIGHT_WINDOW")) {
        std::string v(s);
        auto colon = v.find(':');
        if (colon != std::string::npos) {
          win_lo = std::strtoull(v.substr(0, colon).c_str(), nullptr, 0);
          win_hi = std::strtoull(v.substr(colon + 1).c_str(), nullptr, 0);
        }
      }
    }
    return addr >= win_lo && addr < win_hi;
  }
};

inline NtxStats& ntx_stats() {
  static NtxStats stats;
  return stats;
}

} // namespace vortex
