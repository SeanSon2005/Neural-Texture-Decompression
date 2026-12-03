#include "ntx_core.h"
#include "ntx_stats.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>

using namespace vortex;

namespace {

uint64_t env_u64(const char* name, uint64_t dflt) {
  const char* s = std::getenv(name);
  if (!s || !*s) return dflt;
  std::string v(s);
  if (v == "inf" || v == "INF") return UINT64_MAX;
  return std::strtoull(s, nullptr, 0);
}

std::string env_str(const char* name, const char* dflt = "") {
  const char* s = std::getenv(name);
  return (s && *s) ? std::string(s) : std::string(dflt);
}

[[noreturn]] void ntx_fatal(const std::string& msg) {
  std::cerr << "*** NTX: " << msg << std::endl;
  std::abort();
}

uint64_t key_of(uint32_t core_id, uint32_t wid) { return (uint64_t(core_id) << 32) | wid; }

} // namespace

NtxCore::~NtxCore() {
  if (started_ && !reported_) write_reports();   // partial run: still leave a record
}

void NtxCore::load_config() {
  loaded_ = true;
  std::string trace = env_str("NTX_TRACE");
  if (trace.empty()) ntx_fatal("vx_ntx_pop executed but NTX_TRACE is not set");
  policy_name_ = env_str("NTX_POLICY", "bins");
  if (policy_name_ == "any") policy_ = Policy::Any;
  else if (policy_name_ == "fifo") policy_ = Policy::Fifo;
  else if (policy_name_ == "bins") policy_ = Policy::Bins;
  else ntx_fatal("NTX_POLICY must be any, fifo or bins");
  tile_            = VX_CFG_NUM_THREADS;
  B_               = (uint32_t)env_u64("NTX_B", tile_);
  Q_               = (uint32_t)env_u64("NTX_Q", 64);
  S_               = (uint32_t)env_u64("NTX_S", 8);
  W_               = env_u64("NTX_W", UINT64_MAX);
  admit_per_cycle_ = (uint32_t)env_u64("NTX_ADMIT", 1);
  enq_lat_         = env_u64("NTX_ENQ_LAT", 1);
  dispatch_lat_    = env_u64("NTX_DISPATCH_LAT", 2);
  stats_path_      = env_str("NTX_STATS");
  log_path_        = env_str("NTX_LOG");
  if (B_ == 0 || Q_ == 0 || S_ == 0 || admit_per_cycle_ == 0)
    ntx_fatal("NTX_B, NTX_Q, NTX_S and NTX_ADMIT must be positive");

  std::ifstream g(trace, std::ios::binary);
  if (!g) ntx_fatal("cannot open NTX_TRACE " + trace);
  g.seekg(0, std::ios::end);
  size_t bytes = g.tellg();
  g.seekg(0);
  if (bytes % 12 != 0 || bytes == 0) ntx_fatal("NTX_TRACE must hold uint32 (arrival, request, decoder) triples");
  std::vector<uint32_t> words(bytes / 4);
  g.read(reinterpret_cast<char*>(words.data()), bytes);
  entries_.resize(bytes / 12);
  for (size_t i = 0; i < entries_.size(); ++i) {
    auto& e = entries_[i];
    e.arrive = words[3 * i];
    e.req    = words[3 * i + 1];
    e.dec    = words[3 * i + 2];
    if (e.req > NTX_HDR_INDEX) ntx_fatal("request index does not fit the 24-bit header field");
    if (i && e.arrive < entries_[i - 1].arrive) ntx_fatal("trace arrivals must be non-decreasing");
  }
}

bool NtxCore::can_admit(const Entry& e) const {
  if (held_ >= Q_) return false;
  if (policy_ != Policy::Bins) return true;
  for (auto& b : bins_) if (b.dec == e.dec) return true;
  return bins_.size() < S_;
}

void NtxCore::admit(uint32_t id) {
  auto& e = entries_[id];
  e.admit   = now_;
  e.visible = now_ + enq_lat_;
  ++held_;
  if (policy_ != Policy::Bins) {
    fifo_.push_back(id);
    return;
  }
  for (auto& b : bins_) {
    if (b.dec == e.dec) { b.q.push_back(id); return; }
  }
  bins_.push_back(Bin{e.dec, {id}});
}

void NtxCore::dispatch(size_t bin, uint32_t count, Reason why) {
  auto& q = bins_[bin].q;
  ++batches_[why];
  batch_rows_ += count;
  while (count) {
    Tile t;
    t.ready_at = now_ + dispatch_lat_;
    while (count && t.count < tile_) {
      uint32_t id = q.front();
      q.pop_front();
      entries_[id].dispatch = now_;
      t.ent.push_back(id);
      ++t.count;
      --count;
    }
    ready_.push_back(std::move(t));
  }
}

bool NtxCore::take_tile(Tile* tile) {
  if (policy_ == Policy::Bins) {
    if (ready_.empty() || ready_.front().ready_at > now_) return false;
    *tile = std::move(ready_.front());
    ready_.pop_front();
  } else {
    if (fifo_.empty() || entries_[fifo_.front()].visible > now_) return false;
    uint32_t dec = entries_[fifo_.front()].dec;
    *tile = Tile{};
    while (!fifo_.empty() && tile->count < tile_) {
      auto& e = entries_[fifo_.front()];
      if (e.visible > now_) break;
      if (policy_ == Policy::Fifo && e.dec != dec) break;
      e.dispatch = now_;
      tile->ent.push_back(fifo_.front());
      ++tile->count;
      fifo_.pop_front();
    }
    ++batches_[R_FULL];   // one "batch" per FIFO tile; occupancy says how full it was
    batch_rows_ += tile->count;
  }
  held_ -= tile->count;
  ++tiles_;
  tile_rows_ += tile->count;
  return true;
}

bool NtxCore::finished() const {
  return next_src_ == entries_.size() && held_ == 0;
}

uint32_t NtxCore::header(const Tile& t, uint32_t row) const {
  if (row >= t.count) return 0;
  return NTX_HDR_VALID | entries_[t.ent[row]].req;
}

void NtxCore::tick(uint64_t cycle) {
  if (!started_ || cycle == last_cycle_) return;
  last_cycle_ = cycle;
  now_ = cycle - t0_;
  ++cycles_;

  // 1) Source -> buffer: admit arrived requests in order; a blocked head blocks the rest.
  bool blocked = false;
  for (uint32_t k = 0; k < admit_per_cycle_ && next_src_ < entries_.size(); ++k) {
    auto& e = entries_[next_src_];
    if (e.arrive > now_) break;
    if (!can_admit(e)) { blocked = true; break; }
    admit((uint32_t)next_src_++);
  }
  if (blocked) ++backpressure_cycles_;

  // 2) Bin dispatch.
  if (policy_ == Policy::Bins) {
    bool drain = (next_src_ == entries_.size());
    for (size_t i = 0; i < bins_.size(); ++i) {
      auto& q = bins_[i].q;
      auto visible = [&] {
        uint32_t v = 0;
        for (auto id : q) { if (entries_[id].visible > now_) break; ++v; }
        return v;
      };
      uint32_t vis = visible();
      while (vis >= B_) { dispatch(i, B_, R_FULL); vis -= B_; }
      if (vis > 0) {
        uint64_t age = now_ - entries_[q.front()].admit;
        if (W_ != UINT64_MAX && age >= W_) dispatch(i, vis, R_TIMEOUT);
        else if (drain && vis == q.size()) dispatch(i, vis, R_DRAIN);
      }
    }
    // Head blocked while a decoder warp starves: dispatch the oldest bin early.
    if (blocked && ready_.empty() && !pending_.empty()) {
      size_t best = SIZE_MAX;
      for (size_t i = 0; i < bins_.size(); ++i) {
        auto& q = bins_[i].q;
        if (q.empty() || entries_[q.front()].visible > now_) continue;
        if (best == SIZE_MAX || entries_[q.front()].admit < entries_[bins_[best].q.front()].admit) best = i;
      }
      if (best != SIZE_MAX) {
        uint32_t vis = 0;
        for (auto id : bins_[best].q) { if (entries_[id].visible > now_) break; ++vis; }
        dispatch(best, std::min(vis, B_), R_EVICT);
      }
    }
    bins_.erase(std::remove_if(bins_.begin(), bins_.end(), [](const Bin& b) { return b.q.empty(); }),
                bins_.end());
  }

  // 3) Serve waiting pops in order.
  while (!pending_.empty()) {
    auto& p = pending_.front();
    Tile tile;
    uint64_t key = key_of(p.core_id, p.trace->wid);
    if (take_tile(&tile)) {
      for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
        if (!p.trace->tmask.test(t)) continue;
        p.trace->dst_data[t].i = header(tile, p.trace->src_data[0].at(t).u);
      }
      cur_tile_[key] = std::move(tile);
    } else if (finished()) {
      for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t)
        if (p.trace->tmask.test(t)) p.trace->dst_data[t].i = NTX_HDR_END;
      cur_tile_.erase(key);
      ++end_pops_;
    } else {
      break;
    }
    responses_[p.core_id].push_back(Response{p.trace, p.block_id, cycle + dispatch_lat_});
    pending_.pop_front();
  }
  starved_pop_cycles_ += pending_.size();
  queue_sum_ += held_;
  queue_max_ = std::max<uint64_t>(queue_max_, held_);
}

void NtxCore::post_pop(uint32_t core_id, instr_trace_t* trace, uint32_t block_id) {
  if (!loaded_) load_config();
  if (!started_) {
    started_ = true;
    t0_ = SimPlatform::instance().cycles();
  }
  trace->dst_data.assign(VX_CFG_NUM_THREADS, reg_data_t{});
  pending_.push_back(Pending{core_id, trace, block_id});
}

void NtxCore::process_get(uint32_t core_id, instr_trace_t* trace) {
  trace->dst_data.assign(VX_CFG_NUM_THREADS, reg_data_t{});
  auto it = cur_tile_.find(key_of(core_id, trace->wid));
  for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
    if (!trace->tmask.test(t)) continue;
    trace->dst_data[t].i = (it == cur_tile_.end()) ? 0 : header(it->second, trace->src_data[0].at(t).u);
  }
}

void NtxCore::process_done(uint32_t core_id, instr_trace_t* trace) {
  trace->dst_data.assign(VX_CFG_NUM_THREADS, reg_data_t{});
  auto it = cur_tile_.find(key_of(core_id, trace->wid));
  uint32_t n = 0;
  if (it == cur_tile_.end()) {
    ++done_invalid_;
  } else {
    for (auto id : it->second.ent) {
      auto& e = entries_[id];
      if (e.is_done) { ++duplicates_; continue; }
      e.is_done = true;
      e.done = now_;
      ++completed_;
      ++n;
      last_done_ = std::max(last_done_, now_);
    }
    cur_tile_.erase(it);
  }
  for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t)
    if (trace->tmask.test(t)) trace->dst_data[t].i = n;
  if (completed_ == entries_.size() && !reported_) write_reports();
}

bool NtxCore::response_ready(uint32_t core_id, uint64_t cycle) const {
  auto it = responses_.find(core_id);
  return it != responses_.end() && !it->second.empty() && it->second.front().ready_at <= cycle;
}

const NtxCore::Response& NtxCore::peek_response(uint32_t core_id) const {
  return responses_.at(core_id).front();
}

void NtxCore::pop_response(uint32_t core_id) {
  responses_.at(core_id).pop_front();
}

void NtxCore::write_reports() {
  reported_ = true;
  std::vector<uint64_t> lat;
  lat.reserve(entries_.size());
  double sum = 0;
  for (auto& e : entries_) {
    if (!e.is_done) continue;
    lat.push_back(e.done - e.arrive);
    sum += double(e.done - e.arrive);
  }
  std::sort(lat.begin(), lat.end());
  auto pct = [&](double p) -> uint64_t {
    if (lat.empty()) return 0;
    size_t i = (size_t)std::ceil(p * lat.size()) - 1;
    return lat[std::min(i, lat.size() - 1)];
  };
  auto& st = ntx_stats();
  if (!stats_path_.empty()) {
    std::ofstream f(stats_path_);
    f << "policy=" << policy_name_ << "\nB=" << B_ << "\nQ=" << Q_ << "\nS=" << S_
      << "\nW=" << (W_ == UINT64_MAX ? std::string("inf") : std::to_string(W_))
      << "\ntile=" << tile_ << "\nenq_lat=" << enq_lat_ << "\ndispatch_lat=" << dispatch_lat_
      << "\nrequests=" << entries_.size() << "\ncompleted=" << completed_
      << "\nduplicates=" << duplicates_ << "\ndone_without_tile=" << done_invalid_
      << "\nmakespan=" << last_done_ << "\ncycles=" << cycles_
      << "\nlat_mean=" << (lat.empty() ? 0.0 : sum / lat.size())
      << "\nlat_p50=" << pct(0.50) << "\nlat_p95=" << pct(0.95) << "\nlat_p99=" << pct(0.99)
      << "\nlat_max=" << (lat.empty() ? 0 : lat.back())
      << "\nbatches_full=" << batches_[R_FULL] << "\nbatches_timeout=" << batches_[R_TIMEOUT]
      << "\nbatches_drain=" << batches_[R_DRAIN] << "\nbatches_evict=" << batches_[R_EVICT]
      << "\nbatch_rows=" << batch_rows_ << "\ntiles=" << tiles_ << "\ntile_rows=" << tile_rows_
      << "\nbackpressure_cycles=" << backpressure_cycles_
      << "\nqueue_mean=" << (cycles_ ? double(queue_sum_) / cycles_ : 0.0)
      << "\nqueue_max=" << queue_max_ << "\nstarved_pop_cycles=" << starved_pop_cycles_
      << "\nend_pops=" << end_pops_
      << "\ntcu_wmma_uops=" << st.tcu_wmma_uops << "\nlsu_weight_bytes=" << st.lsu_weight_bytes
      << "\ndram_weight_bytes=" << st.dram_weight_bytes << "\n";
  }
  if (!log_path_.empty()) {
    std::ofstream f(log_path_);
    f << "req,decoder,arrive,admit,dispatch,done,latency\n";
    for (auto& e : entries_) {
      f << e.req << ',' << e.dec << ',' << e.arrive << ',' << e.admit << ',' << e.dispatch << ','
        << (e.is_done ? std::to_string(e.done) : std::string("")) << ','
        << (e.is_done ? std::to_string(e.done - e.arrive) : std::string("")) << '\n';
    }
  }
}
