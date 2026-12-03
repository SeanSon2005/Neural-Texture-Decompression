// NTX: request buffer that batches neural-texture decode requests by decoder.
//
//   trace file -> NtxSource (open-loop, testbench) -> NtxCore queue / bins -> vx_ntx_pop
//
// A decoder warp issues vx_ntx_pop and blocks until a tile of up to NUM_THREADS requests
// is ready for it; the trace is owned here until then (TEX-style fire-and-wait, so the SFU
// is not blocked). Lanes read the tile's rows with vx_ntx_get and the warp retires the tile
// with vx_ntx_done, which timestamps completion.
//
// Policies (NTX_POLICY):
//   any   one FIFO; a tile is the first <= TILE visible requests, any decoder (scalar path)
//   fifo  one FIFO; a tile is the run of requests at the head sharing the head's decoder
//         (unbatched tensor path: no reordering, partial tiles padded)
//   bins  up to S bins keyed by decoder id. A bin dispatches B requests when it holds B
//         (full), everything it holds when its oldest entry has waited W cycles (timeout),
//         or when the source is exhausted (drain). If the source head is blocked (buffer
//         full or no free bin) while a decoder warp waits with nothing ready, the bin with
//         the oldest entry is dispatched early (evict) -- this keeps the buffer deadlock-free.
// Batches are split into tiles of <= TILE rows. Capacity Q counts every request admitted
// and not yet popped (bins + dispatched tiles). Latency is measured from the request's
// intended arrival, so source backpressure shows up as latency.
//
// Configuration is read from the environment at the first vx_ntx_pop (SimX runs in the
// host process, so the host sets it right before launch): NTX_TRACE (required),
// NTX_POLICY, NTX_B, NTX_Q, NTX_W (cycles, or "inf"), NTX_S, NTX_ADMIT (requests admitted
// per cycle), NTX_ENQ_LAT, NTX_DISPATCH_LAT, NTX_STATS (key=value summary), NTX_LOG
// (per-request CSV). Trace: uint32 [n][3] = (arrival cycle, request index, decoder id),
// arrival cycles non-decreasing and relative to the first pop.

#pragma once

#include <cstdint>
#include <deque>
#include <map>
#include <string>
#include <vector>
#include "instr_trace.h"

namespace vortex {

// Header word returned by vx_ntx_pop / vx_ntx_get.
constexpr uint32_t NTX_HDR_VALID = 0x80000000u;
constexpr uint32_t NTX_HDR_END   = 0x40000000u;
constexpr uint32_t NTX_HDR_INDEX = 0x00ffffffu;

class NtxCore {
public:
  NtxCore() = default;

  // Called by every core's SFU each cycle; work happens once per cycle.
  void tick(uint64_t cycle);

  // vx_ntx_pop: parked until a tile (or end of stream) is available.
  void post_pop(uint32_t core_id, instr_trace_t* trace, uint32_t block_id);
  // vx_ntx_get / vx_ntx_done: synchronous.
  void process_get(uint32_t core_id, instr_trace_t* trace);
  void process_done(uint32_t core_id, instr_trace_t* trace);

  // Completed pops for one core, in order; ready once cycle >= ready_at.
  struct Response {
    instr_trace_t* trace;
    uint32_t       block_id;
    uint64_t       ready_at;
  };
  bool response_ready(uint32_t core_id, uint64_t cycle) const;
  const Response& peek_response(uint32_t core_id) const;
  void pop_response(uint32_t core_id);

  ~NtxCore();

private:
  enum class Policy { Any, Fifo, Bins };
  enum Reason { R_FULL, R_TIMEOUT, R_DRAIN, R_EVICT, R_NUM };

  struct Entry {
    uint32_t req = 0, dec = 0;
    uint64_t arrive = 0, admit = 0, visible = 0, dispatch = 0, done = 0;
    bool     is_done = false;
  };
  struct Bin {
    uint32_t dec;
    std::deque<uint32_t> q;   // entry ids, admission order
  };
  struct Tile {
    uint32_t count = 0;
    std::vector<uint32_t> ent;
    uint64_t ready_at = 0;
  };
  struct Pending {
    uint32_t core_id;
    instr_trace_t* trace;
    uint32_t block_id;
  };

  void load_config();
  bool can_admit(const Entry& e) const;
  void admit(uint32_t id);
  void dispatch(size_t bin, uint32_t count, Reason why);
  bool take_tile(Tile* tile);
  bool finished() const;
  uint32_t header(const Tile& t, uint32_t row) const;
  void write_reports();

  bool loaded_ = false, started_ = false, reported_ = false;
  Policy   policy_ = Policy::Bins;
  uint32_t B_ = 8, Q_ = 64, S_ = 8, tile_ = 8, admit_per_cycle_ = 1;
  uint64_t W_ = UINT64_MAX, enq_lat_ = 1, dispatch_lat_ = 2;
  std::string stats_path_, log_path_, policy_name_;

  std::vector<Entry> entries_;
  size_t   next_src_ = 0;
  uint64_t t0_ = 0, now_ = 0, last_cycle_ = UINT64_MAX;
  std::deque<uint32_t> fifo_;
  std::vector<Bin> bins_;
  std::deque<Tile> ready_;
  uint32_t held_ = 0;
  std::map<uint64_t, Tile> cur_tile_;   // (core, warp) -> tile being decoded
  std::deque<Pending> pending_;
  std::map<uint32_t, std::deque<Response>> responses_;

  // counters
  uint64_t completed_ = 0, duplicates_ = 0, done_invalid_ = 0;
  uint64_t batches_[R_NUM] = {}, batch_rows_ = 0, tiles_ = 0, tile_rows_ = 0;
  uint64_t backpressure_cycles_ = 0, queue_sum_ = 0, queue_max_ = 0, cycles_ = 0;
  uint64_t starved_pop_cycles_ = 0, end_pops_ = 0, last_done_ = 0;
};

} // namespace vortex
