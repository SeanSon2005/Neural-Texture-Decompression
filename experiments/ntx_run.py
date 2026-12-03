"""Run one ntc_batch point on SimX and collect its NTX report.

Each point runs the prebuilt binary in its own directory (so points run in parallel), with
the NTX_* knobs in its environment. Results come from the NTX stats file plus the host's
PASSED/FAILED line (bit-exact outputs and request conservation).
"""

import os
import re
import subprocess
import time

HOME = os.path.expanduser("~")
BUILD = os.environ.get("NTD_BUILD", os.path.join(HOME, "ntd-build"))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def export_dir(hidden=32):
    return os.path.join(ROOT, "data", "export", f"h{hidden}")


def run_point(name, vec, trace, outdir, mode="tcu", warps=4, hidden=32, knobs=None, timeout=3600):
    """knobs: NTX_* settings without the prefix, e.g. {"POLICY": "bins", "B": 8}."""
    app = os.path.join(BUILD, "tests", "regression", "ntc_batch")
    wd = os.path.join(outdir, name)
    os.makedirs(wd, exist_ok=True)
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.path.join(BUILD, "sw", "runtime")
    env["VORTEX_DRIVER"] = "simx"
    env["NTX_STATS"] = os.path.join(wd, "ntx_stats.txt")
    env["NTX_LOG"] = os.path.join(wd, "requests.csv")
    for k in list(env):
        if k.startswith("NTX_") and k not in ("NTX_STATS", "NTX_LOG"):
            del env[k]
    for k, v in (knobs or {}).items():
        env[f"NTX_{k}"] = str(v)
    cmd = [os.path.join(app, "ntc_batch"), "-k", os.path.join(app, "kernel.vxbin"),
           "-e", export_dir(hidden), "-v", vec, "-t", trace, "-m", mode, "-w", str(warps)]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=wd, env=env, capture_output=True, text=True, timeout=timeout)
        out = p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or "") + "\nTIMEOUT"
    wall = time.time() - t0
    with open(os.path.join(wd, "run.log"), "w") as f:
        f.write(" ".join(cmd) + "\n" + out)
    row = {"point": name, "mode": mode, "warps": warps, "hidden": hidden, "vec": vec,
           "trace": os.path.basename(trace), "wall_s": round(wall, 1),
           "passed": "PASSED!" in out}
    m = re.search(r"PERF: instrs=(\d+), cycles=(\d+)", out)
    if m:
        row["instrs"], row["cycles"] = int(m.group(1)), int(m.group(2))
    st = os.path.join(wd, "ntx_stats.txt")
    if os.path.exists(st):
        for line in open(st):
            k, _, v = line.strip().partition("=")
            if not k:
                continue
            try:
                row[k] = float(v) if "." in v else int(v)
            except ValueError:
                row[k] = v
    log = os.path.join(wd, "requests.csv")
    if os.path.exists(log):
        split_latency(row, log)
    derive(row)
    return row


def split_latency(row, path):
    """Latency = source wait (arrive->admit) + buffer wait (admit->dispatch) + service."""
    import csv
    src, buf, svc = [], [], []
    with open(path) as f:
        for r in csv.DictReader(f):
            if not r["done"]:
                continue
            a, ad, d, dn = (int(r[k]) for k in ("arrive", "admit", "dispatch", "done"))
            src.append(ad - a)
            buf.append(d - ad)
            svc.append(dn - d)
    if not svc:
        return
    def p95(x):
        return sorted(x)[max(0, int(0.95 * len(x)) - 1)]
    row["src_wait_mean"] = round(sum(src) / len(src), 1)
    row["buf_wait_mean"] = round(sum(buf) / len(buf), 1)
    row["buf_wait_max"] = max(buf)
    row["service_mean"] = round(sum(svc) / len(svc), 1)
    row["service_p95"] = p95(svc)


def derive(row):
    """Metrics the report uses, from raw counters."""
    if row.get("makespan"):
        row["throughput_kcyc"] = round(1000.0 * row["completed"] / row["makespan"], 3)
        row["tcu_uops_per_kcyc"] = round(1000.0 * row.get("tcu_wmma_uops", 0) / row["makespan"], 2)
    if row.get("tiles"):
        row["occupancy"] = round(row["tile_rows"] / (row["tiles"] * row.get("tile", 8)), 4)
        # tensor work spent on real requests: raw uop rate x fraction of rows that are real
        if "tcu_uops_per_kcyc" in row:
            row["tcu_useful_per_kcyc"] = round(row["tcu_uops_per_kcyc"] * row["occupancy"], 2)
    if row.get("completed"):
        row["lsu_weight_B_per_req"] = round(row.get("lsu_weight_bytes", 0) / row["completed"], 1)
        row["dram_weight_B_per_req"] = round(row.get("dram_weight_bytes", 0) / row["completed"], 2)
    return row
