"""Phase 3 directed tests for the NTX request buffer (ntc_batch on SimX).

Every case must decode bit-exactly and retire every request exactly once (the host checks
both and prints PASSED); each case also asserts the buffer behaviour it targets.

  python experiments/phase3_tests.py [--jobs 12] [--only regex]
"""

import argparse
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.ntx_run import BUILD, export_dir, run_point   # noqa: E402
from workloads.gen import make                                   # noqa: E402

N = 384


def workloads():
    exp = export_dir(32)
    t = {}
    def mk(name, **kw):
        paths = make(exp, f"p3_{name}", **kw)
        for p in paths:
            t[(name, os.path.basename(p).rsplit("_", 1)[1][:-4])] = p
    mk("one", n=N, materials=1, arrival_specs=("sat",))
    mk("mix8", n=N, materials=8, arrival_specs=("sat", "r0.25", "r40"))
    mk("small", n=40, materials=1, arrival_specs=("sat",))
    return t


def cases(t):
    tr = lambda w, a: t[(w, a)]
    return [
        # name, vec, trace, mode, knobs, check(row) -> bool, what the check means
        ("single_material", "p3_one", tr("one", "sat"), "tcu", {"POLICY": "bins", "B": 8},
         lambda r: r["occupancy"] == 1.0 and r["batches_full"] == N // 8, "every tile full"),
        ("mixed_bins", "p3_mix8", tr("mix8", "sat"), "tcu", {"POLICY": "bins", "B": 8},
         lambda r: r["occupancy"] > 0.9, "binning fills tiles from interleaved materials"),
        ("mixed_fifo", "p3_mix8", tr("mix8", "sat"), "tcu", {"POLICY": "fifo"},
         lambda r: r["occupancy"] < 0.3, "FIFO tiles stay mostly padding"),
        ("mixed_any_scalar", "p3_mix8", tr("mix8", "sat"), "scalar", {"POLICY": "any"},
         lambda r: r["occupancy"] > 0.9, "scalar warps take any visible requests"),
        ("timeout_partial", "p3_mix8", tr("mix8", "r0.25"), "tcu", {"POLICY": "bins", "B": 8, "W": 2000},
         lambda r: r["batches_timeout"] > 0 and r["buf_wait_max"] <= 2000 and r["backpressure_cycles"] == 0,
         "unloaded: partial batches on timeout, no request waits in a bin longer than W"),
        ("w_zero", "p3_mix8", tr("mix8", "r40"), "tcu", {"POLICY": "bins", "B": 8, "W": 0},
         lambda r: r["batches_timeout"] > 0, "W=0 dispatches whatever is visible"),
        ("q_less_than_b", "p3_mix8", tr("mix8", "sat"), "tcu", {"POLICY": "bins", "B": 16, "Q": 8},
         lambda r: r["batches_full"] == 0 and r["batches_evict"] > 0,
         "a bin can never reach B > Q; eviction keeps the buffer live"),
        ("backpressure", "p3_mix8", tr("mix8", "sat"), "tcu", {"POLICY": "bins", "B": 8, "Q": 16},
         lambda r: r["backpressure_cycles"] > 0, "a small buffer pushes back on the source"),
        ("drain", "p3_small", tr("small", "sat"), "tcu", {"POLICY": "bins", "B": 64},
         lambda r: r["batches_drain"] > 0 and r["batches_full"] == 0, "end of trace flushes partial bins"),
        ("more_materials_than_bins", "p3_mix8", tr("mix8", "sat"), "tcu", {"POLICY": "bins", "B": 8, "S": 2},
         lambda r: r["batches_evict"] + r["batches_full"] > 0 and r["queue_max"] <= 64,
         "8 decoders share 2 bins"),
        ("one_warp", "p3_mix8", tr("mix8", "sat"), "tcu", {"POLICY": "bins", "B": 8}, None,
         "single decoder warp"),
        ("determinism_a", "p3_mix8", tr("mix8", "r40"), "tcu", {"POLICY": "bins", "B": 8, "W": 256}, None, ""),
        ("determinism_b", "p3_mix8", tr("mix8", "r40"), "tcu", {"POLICY": "bins", "B": 8, "W": 256}, None, ""),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    outdir = os.path.join(BUILD, "p3")
    cs = [c for c in cases(workloads()) if re.search(args.only, c[0])]

    def go(c):
        name, vec, trace, mode, knobs, _, _ = c
        return run_point(name, vec, trace, outdir, mode=mode, warps=1 if name == "one_warp" else 4,
                         knobs=knobs)

    with ThreadPoolExecutor(args.jobs) as ex:
        rows = list(ex.map(go, cs))
    by = {r["point"]: r for r in rows}
    fails = 0
    for (name, _, _, _, _, check, what), r in zip(cs, rows):
        ok = r["passed"] and (check is None or check(r))
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name:26s} occ={r.get('occupancy')} "
              f"full/timeout/drain/evict={r.get('batches_full')}/{r.get('batches_timeout')}/"
              f"{r.get('batches_drain')}/{r.get('batches_evict')} bp={r.get('backpressure_cycles')} "
              f"p95={r.get('lat_p95')} makespan={r.get('makespan')}  {what}")
    if "determinism_a" in by and "determinism_b" in by:
        same = all(by["determinism_a"].get(k) == by["determinism_b"].get(k)
                   for k in ("cycles", "makespan", "lat_p95", "tcu_wmma_uops"))
        fails += not same
        print(f"{'PASS' if same else 'FAIL'} determinism                 identical cycles on rerun")
    if "mixed_bins" in by and "w_zero" in by:
        print(f"info: policy changes timing (makespan mixed_bins={by['mixed_bins'].get('makespan')}, "
              f"mixed_fifo={by.get('mixed_fifo', {}).get('makespan')}) but never outputs (all bit-exact)")
    print("all cases ok" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
