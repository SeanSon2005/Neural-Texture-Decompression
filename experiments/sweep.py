"""Phase 4 sweeps (E1-E6) on SimX: 1 core, 4 warps, 8 threads, H=32, int8 TCU.

  python experiments/sweep.py [--studies E1 E2 ...] [--n 1024] [--jobs 14]

Writes results/phase4/sweep.csv (one row per point: study, knobs, NTX counters, derived
metrics) and run_manifest.json (git SHAs, configs). E1 runs first: its saturated
batched-tensor throughput C (requests per kilocycle) sets the arrival rates of the other
studies (0.3C, 0.6C, 0.9C), so "load" means the same thing everywhere.

  E1 baselines       scalar(any) / unbatched tensor(fifo) / batched tensor(bins) x 1 and 8 materials, saturated
  E2 batch size      B in {8,16,32,64} (Q = 8B, W = inf), 8 materials, saturated and 0.6C
  E3 wait vs load    W in {0,1k,4k,16k,64k,256k,inf} x {0.1C..0.9C, saturated}, plus unbatched
  E4 capacity        Q in {16..256} x S in {1,2,4,8} at 0.9C, W = W* (best finite W from E3)
  E5 access patterns #materials {1,2,4,8}, Zipf(1), run length {1,4,16,64}, screen scan;
                     fifo vs bins (W=inf, and W* under load), saturated and 0.6C
  E6 weight traffic  read from the E1/E5 rows (LSU and DRAM bytes in the weight window)
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.ntx_run import BUILD, ROOT, export_dir, run_point   # noqa: E402
from workloads.gen import make                                        # noqa: E402

OUT = os.path.join(ROOT, "results", "phase4")
RUNS = os.path.join(BUILD, "p4")
BINS = {"POLICY": "bins", "B": 8, "Q": 64, "S": 8}


def git_sha(path):
    try:
        return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


class Sweep:
    def __init__(self, n, jobs):
        self.n, self.jobs = n, jobs
        self.exp = export_dir(32)
        self.made = {}

    def workload(self, name, specs, **kw):
        """Request set `name` with traces for the given arrival specs (generated once)."""
        need = [s for s in specs if (name, s) not in self.made]
        if need:
            for p, s in zip(make(self.exp, f"p4_{name}", n=self.n, arrival_specs=need, **kw), need):
                self.made[(name, s)] = p
        return {s: self.made[(name, s)] for s in specs}

    def run(self, points):
        def go(p):
            row = run_point(p["name"], p["vec"], p["trace"], RUNS, mode=p["mode"], knobs=p["knobs"])
            row.update({"study": p["study"], "workload": p["workload"], "load": p["load"]})
            for k, v in p["knobs"].items():
                row[f"knob_{k}"] = v
            return row
        with ThreadPoolExecutor(self.jobs) as ex:
            rows = list(ex.map(go, points))
        bad = [r["point"] for r in rows if not r["passed"]]
        print(f"  {len(rows)} points, {len(rows) - len(bad)} bit-exact + conserved"
              + (f"; FAILED: {bad}" if bad else ""), flush=True)
        return rows


def point(study, workload, traces, load, mode, knobs, tag=""):
    return {"name": f"{study}_{workload}_{load}_{mode}_{knobs['POLICY']}{tag}",
            "study": study, "workload": workload, "vec": f"p4_{workload}", "trace": traces[load],
            "load": load, "mode": mode, "knobs": dict(knobs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--studies", nargs="+", default=["E1", "E2", "E3", "E4", "E5"])
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--jobs", type=int, default=14)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    sw = Sweep(args.n, args.jobs)
    rows = []
    t0 = time.time()

    # E1 always runs: it measures C.
    print("E1 baselines", flush=True)
    pts = []
    for wl, m in (("mix1", 1), ("mix8", 8)):
        tr = sw.workload(wl, ["sat"], materials=m)
        pts += [point("E1", wl, tr, "sat", "scalar", {"POLICY": "any"}),
                point("E1", wl, tr, "sat", "tcu", {"POLICY": "fifo"}),
                point("E1", wl, tr, "sat", "tcu", BINS)]
    e1 = sw.run(pts)
    rows += e1
    C = next(r["throughput_kcyc"] for r in e1 if r["workload"] == "mix8" and r.get("policy") == "bins")
    rates = {f: f"r{round(f * C, 3)}" for f in (0.1, 0.3, 0.6, 0.9)}
    print(f"  capacity C = {C} requests/kcycle (batched tensor, 8 materials, saturated); "
          f"loads {rates}", flush=True)

    def load_specs(*fracs):
        return [rates[f] if f != "sat" else "sat" for f in fracs]

    def label(spec):
        for f, s in rates.items():
            if s == spec:
                return f"{f}C"
        return spec

    def P(study, wl, traces, spec, mode, knobs, tag=""):
        p = point(study, wl, traces, spec, mode, knobs, tag)
        p["load"] = label(spec)
        p["name"] = f"{study}_{wl}_{label(spec)}_{mode}_{knobs['POLICY']}{tag}"
        return p

    # E3 first among the knob studies: it finds the useful range of W. A bin only fills at the
    # per-decoder arrival rate, so W is meaningful relative to B / (rate / #decoders), which is
    # tens of kilocycles here, not the few hundred cycles of a single tile's queueing.
    Wstar = "inf"
    if "E3" in args.studies:
        print("E3 wait vs load", flush=True)
        specs = load_specs(0.1, 0.3, 0.6, 0.9, "sat")
        tr = sw.workload("mix8", specs, materials=8)
        Ws = (0, 1024, 4096, 16384, 65536, 262144, "inf")
        pts = [P("E3", "mix8", tr, s, "tcu", dict(BINS, W=W), f"_W{W}") for W in Ws for s in specs]
        pts += [P("E3", "mix8", tr, s, "tcu", {"POLICY": "fifo"}) for s in specs]
        e3 = sw.run(pts)
        rows += e3
        # W*: the finite W with the lowest P95 at 0.6C (the default bounded wait for E4/E5).
        cand = [r for r in e3 if r["load"] == "0.6C" and r.get("policy") == "bins" and r["W"] != "inf"]
        Wstar = int(min(cand, key=lambda r: r["lat_p95"])["W"])
        print(f"  W* = {Wstar} cycles", flush=True)

    if "E2" in args.studies:
        print("E2 batch size", flush=True)
        specs = load_specs("sat", 0.6)
        tr = sw.workload("mix8", specs, materials=8)
        pts = []
        for B in (8, 16, 32, 64):
            for s in specs:   # Q = 8B: room for every bin to fill, so only B changes
                pts.append(P("E2", "mix8", tr, s, "tcu", dict(BINS, B=B, Q=8 * B, W="inf"), f"_B{B}"))
        rows += sw.run(pts)

    if "E4" in args.studies:
        print("E4 capacity", flush=True)
        specs = load_specs(0.9)
        tr = sw.workload("mix8", specs, materials=8)
        pts = [P("E4", "mix8", tr, specs[0], "tcu", dict(BINS, Q=Q, S=S, W=Wstar), f"_Q{Q}_S{S}")
               for Q in (16, 32, 64, 128, 256) for S in (1, 2, 4, 8)]
        rows += sw.run(pts)

    if "E5" in args.studies:
        print("E5 access patterns", flush=True)
        specs = load_specs("sat", 0.6)
        patterns = [(f"mix{m}", dict(materials=m)) for m in (1, 2, 4, 8)]
        patterns += [("zipf8", dict(materials=8, dist="zipf", s=1.0))]
        patterns += [(f"run{r}", dict(materials=8, run=r)) for r in (4, 16, 64)]
        patterns += [("screen8", dict(materials=8, screen=True))]
        pts = []
        for wl, kw in patterns:
            tr = sw.workload(wl, specs, **kw)
            for s in specs:
                pts.append(P("E5", wl, tr, s, "tcu", {"POLICY": "fifo"}))
                pts.append(P("E5", wl, tr, s, "tcu", dict(BINS, W="inf"), "_Winf"))
                if s != "sat":
                    pts.append(P("E5", wl, tr, s, "tcu", dict(BINS, W=Wstar), f"_W{Wstar}"))
        rows += sw.run(pts)

    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(OUT, "sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    manifest = {"capacity_C": C, "loads": rates, "W_star": Wstar, "n": args.n, "hidden": 32,
                "platform": "SimX, 1 cluster x 1 core, 4 warps, 8 threads, TEX + int8 TCU",
                "configs": "-DVX_CFG_EXT_TEX_ENABLE -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_TCU_INT8_ENABLE "
                           "-DVX_CFG_NUM_THREADS=8",
                "decoder_warps": 4, "repo_sha": git_sha(ROOT),
                "vortex_sha": git_sha(os.path.join(ROOT, "vortex")),
                "studies": args.studies, "points": len(rows), "wall_s": round(time.time() - t0)}
    with open(os.path.join(OUT, "run_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"wrote {OUT}/sweep.csv ({len(rows)} points) in {manifest['wall_s']} s")
    if any(not r["passed"] for r in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
