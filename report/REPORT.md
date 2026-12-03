# Material-Aware Request Batching for Neural Texture Decoding on Vortex

*Draft report, CS254A Project 18. Numbers are from `results/phase4/` (SimX, 1 core,
4 warps, 8 threads, TEX + int8 TCU, H = 32); every figure regenerates with one command
(see "Reproducing").*

## 1. Question and answer

**Does material-aware request batching improve tensor-unit utilization and throughput
without excessive latency, and how do material access patterns change the answer?**

Yes, wherever the unbatched tensor path is overloaded, and that happens at loads lower
than one might expect. One int8 WMMA tile holds 8 requests of one material, and its cost
does not depend on how many of its rows are real: about 4.4k cycles of machine time per
tile with 4 decoder warps (8 / 1.83 requests per kcycle). Without
batching, a tile carries the run of same-material requests at the head of the queue. With
8 interleaved materials that run is about 1.1 requests, so tiles are 14% full, and the
decoder saturates at 0.29 requests/kcycle. That is only 16% of the 1.83 requests/kcycle
the same hardware reaches with full tiles (C). Above that point the unbatched queue grows
without bound. A material-aware buffer (8 bins, B = 8, max wait W = 64k cycles) keeps
tiles 93-98% full:

| offered load | unbatched throughput | batched throughput | gain | P95, batched / unbatched |
|---|---|---|---|---|
| 0.1C | 0.181 | 0.181 | 1.00x | 1.04 (W = 4k) |
| 0.3C | 0.288 | 0.527 | 1.83x | 0.05 |
| 0.6C | 0.289 | 1.055 | 3.65x | 0.03 |
| 0.9C | 0.289 | 1.609 | 5.57x | 0.02 |
| saturated | 0.290 | 1.828 | 6.30x | 0.16 |

(requests/kcycle; "excessive latency" = P95 above 2x the unbatched P95 at the same rate
and mix, as fixed in `docs/PROPOSAL.md`). Useful tensor work rises the same way: WMMA uops
per kcycle spent on real rows go from 10.4 to 65.8 at saturation. Below the unbatched
capacity (0.1C) batching cannot raise throughput (the source is the limit), and waiting
only adds latency: only W <= 4k stays within the 2x bound there.

**Access patterns decide whether there is anything to win.** With 1 material, or with long
same-material runs (run length >= 16), FIFO tiles are already full, and batching changes
nothing (within 4%). With 2-8 interleaved materials (uniform or Zipf) batching gives 3.9-6.3x
throughput at saturation. Spatially coherent screens (`screen8`, `run4`) sit in between:
FIFO tiles are about 55-60% full, batching gives 1.6-1.7x at saturation, but at 0.6C
batching *raises* P95 (66-79k vs 39-40k cycles, ratio up to 2.0). There, the unbatched
path is not overloaded and the extra waiting is pure cost.

## 2. What was built

| Piece | Where | Reproduced / adapted / new |
|---|---|---|
| int8 NTC-style model: 2 latent pyramids (TEX stages) x 4 mips x 4 ch, MLP 32-H-H-8, QAT | `ntc/` | adapted from NTC (Vaidyanathan et al.): trained here, int8, TEX-exact |
| Bit-exact reference decoder + exported atlases | `ntc/reference.py`, `ntc/export.py` | new |
| Feature lookup with TEX hardware (bilinear, mips) from a per-stage atlas | `ntc_common/ntc_decode.h` | reproduced idea (NGPC encoding engine) on stock TEX |
| Scalar decoder (one request per lane) | `ntc_scalar` | baseline |
| Tensor decoder: TEX writes the WMMA A fragment in registers; lane-local requantize/repack via an output-row permutation | `ntc_tcu`, `ntc_decode.h` | new mapping (NGPC's encoding+MLP fusion, on a GPGPU TCU) |
| **NTX request buffer in SimX**: open-loop trace source, bounded queue, S bins keyed by decoder id, B / Q / W / S knobs, `vx_ntx_pop/get/done` | `vortex/sim/simx/ntx/`, `sw/kernel/include/vx_ntx.h` | **new (main contribution)** |
| Decoder-warp kernel `pop -> decode -> done` | `ntc_batch` | new |
| Counters: WMMA uops, weight bytes at LSU and DRAM | `ntx_stats.h` hooks in TCU, LSU, memory | new |

### 2.1 The request buffer

A decoder warp issues `vx_ntx_pop(row)`, and it blocks until a tile is ready. The SFU
parks the instruction in `NtxCore` the way it parks a TEX request, so other warps keep
issuing. The pop returns, per lane, a header for one tile row (valid bit, request index).
`vx_ntx_get(row)` reads further rows (each tensor lane needs two). `vx_ntx_done()`
timestamps the tile. Policies:

- `any`: FIFO, any 8 requests (scalar path).
- `fifo`: the same-material run at the queue head (unbatched tensor).
- `bins`: dispatch a bin's B requests when it is full, everything it holds after W cycles,
  or everything at end of stream. If the source is blocked while a decoder starves, the
  oldest bin goes early ("evict"), which is what makes Q < B and S < #materials safe.

Latency is measured from the intended arrival, so source backpressure counts. All knobs
are read from the environment at the first pop (SimX runs inside the host process), so
sweeps need no rebuilds.

### 2.2 Verification

- Every Vortex output byte equals the reference decoder's: Phase 2 checks at H = 16/32/64,
  and all 119 sweep points.
- Every traced request retires exactly once: the host compares the buffer's completed and
  duplicate counts against the trace.
- 13 directed tests (`experiments/phase3_tests.py`): single material, mixed, FIFO, scalar,
  timeout under light load (no request waits in a bin longer than W), W = 0, Q < B,
  backpressure, end-of-trace drain, more materials than bins, one warp, and a determinism
  rerun (identical cycles).
- Stock `demo`, `gfx_tex`, `sgemm_tcu` int8 and the spikes keep their exact Phase 1 cycle
  counts, so the SimX changes are timing-neutral for anything that does not use NTX.

## 3. Results by study

Figures: `results/phase4/fig_E*.png`; all numbers: `results/phase4/summary.md` and
`sweep.csv`.

- **E1 baselines** (`fig_E1`). Saturated, 8 materials: scalar 0.18, unbatched 0.29,
  batched 1.83 requests/kcycle. With 1 material, unbatched and batched tie (1.85 vs 1.91)
  and both beat scalar by about 9x.
- **E2 batch size** (`fig_E2`, Q = 8B, W = inf). B > 8 never helps. Saturated throughput is
  flat (1.83-1.85), and at 0.6C P95 grows linearly with B (83k at B = 8 to 511k at
  B = 64) because a bin must collect B requests. The kernel decodes each 8-row tile
  independently, so a larger batch buys no weight reuse inside the warp; see §4.
- **E3 wait vs load** (`fig_E3`). The useful range of W is set by the per-material arrival
  interval times B, which is 10^4-10^5 cycles here, not the 10^2-10^3 cycles the plan
  assumed. W <= 4k collapses occupancy to about 0.14 at every load and overloads the
  decoder. W = 64k reaches 0.93-0.98 occupancy from 0.6C up. At 0.1C, every W >= 64k
  raises P95 (up to 14x at W = inf) with no throughput gain.
- **E4 capacity** (`fig_E4`, 0.9C, W = 64k). The number of bins dominates. With fewer bins
  than materials (S < 8), the source head blocks on a material without a bin, and
  throughput stays at 0.29-0.50. With S = 8, capacity Q = 64 (S x B) is enough: Q = 16
  still backpressures (0.89 requests/kcycle), Q = 32 nearly recovers (1.57), and
  Q >= 64 reaches 1.61 with zero backpressure.
- **E5 access patterns** (`fig_E5`). See §1. Zipf(1) behaves like uniform: the long tail
  of rare materials keeps FIFO runs short.
- **E6 weight traffic** (`fig_E6`). Batching cuts weight bytes per request because each
  tile's weight loads are shared by more requests:
  - LSU (what the kernel reads): 3054 to 442 B per request on 8 materials, 6.9x less.
  - DRAM fills: 1333 to 262 B per request, 5.1x less.

  With long runs or one material both paths read the same (about 432-446 B per request).
  The 8 materials' tile-layout weights (20.7 KB) exceed the 16 KB L1 data cache, so DRAM
  weight traffic grows with the number of interleaved materials: 18 B per request for
  1 material, 262 B for 8 (batched).
- **E7 quality and size.** Mean PSNR over 8 materials and 8 channels:
  - H = 16: 26.96 dB
  - H = 32: 27.45 dB
  - H = 64: 27.79 dB

  Storage is 3.49-3.54 MB versus 64 MB raw, about 19x. Latent features are over 98% of
  the bytes, so H barely changes size. Quality is latent-limited: widening H buys about
  0.4 dB per doubling. Vortex decodes are bit-exact, so these full-resolution
  reference-decoder numbers are the Vortex numbers.

## 4. Limitations and threats to validity

- **One core, 4 decoder warps, H = 32, 1024 requests per point.** Absolute cycles are
  SimX timing, not RTL. Every result is a ratio on the same platform.
- **Open-loop synthetic source.** Arrivals come from a trace player (a testbench), not
  shader warps. Closed-loop requests (`vx_ntx_req` from shaders) are a stretch goal that
  was not built.
- **No intra-warp weight reuse across tiles.** A batch larger than 8 is split into tiles
  decoded independently. Keeping B fragments resident across M-tiles needs more
  registers than the 32 FP registers WMMA already uses at H = 32. That is why B > 8 shows
  no gain. Weight savings come from fuller tiles, not from reuse.
- **Simulator-side engineering choices, which deviate from Vortex upstream conventions:**
  - Knobs travel by environment variable, not DCRs.
  - The two weight-traffic counters and the WMMA counter are process-wide hooks
    (`ntx_stats.h`), not channel-routed `PerfStats`/MPM CSRs.
  - The buffer is owned by each core's SFU but replays one trace, so it is single-core
    only.

  These keep the change small, but they would need rework to go upstream.
- **"Excessive latency" threshold (2x unbatched P95) is our choice**, provisional pending
  the instructor. The full throughput-vs-P95 curves are reported so a different threshold
  can be read off.
- **8 trained materials,** so the plan's 16-material point was not run.

## 5. Reproducing

```bash
cd ~/ntd
bash experiments/phase1_smoke.sh                       # stock tests + TEX/TCU spike
bash experiments/phase2_check.sh                       # Phase 2 decoders, bit-exact, H = 16/32/64
~/ntd-venv/bin/python experiments/phase3_tests.py      # NTX directed tests
~/ntd-venv/bin/python experiments/sweep.py             # E1-E6 -> results/phase4/sweep.csv (~2 min, 15 jobs)
~/ntd-venv/bin/python experiments/plot.py              # figures + summary.md (E7 from results/ntc_quality_size.csv)
```
