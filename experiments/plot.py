"""Figures for the Phase 4 studies, from results/phase4/sweep.csv.

  python experiments/plot.py            -> results/phase4/fig_E*.png + summary.md

One measure per panel (never two y-scales); categorical colours in a fixed order, one hue
per entity across every figure (scalar / unbatched / batched always look the same).
"""

import csv
import json
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "phase4")

# Reference categorical palette (dataviz skill), fixed order, light surface.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
PATH = {"scalar": ("scalar", SERIES[2]), "fifo": ("unbatched tensor", SERIES[1]),
        "bins": ("batched tensor", SERIES[0])}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 6, "figure.dpi": 150,
})


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return x


def load():
    with open(os.path.join(OUT, "sweep.csv")) as f:
        rows = [{k: num(v) for k, v in r.items()} for r in csv.DictReader(f)]
    for r in rows:
        r["path"] = "scalar" if r["mode"] == "scalar" else r["policy"]
        r["series"] = r["path"] if r["path"] != "bins" or math.isinf(wnum(r["W"])) else "bins_w"
    return rows


SERIES_KEYS = {"scalar": ("scalar", SERIES[2]), "fifo": ("unbatched tensor", SERIES[1]),
               "bins": ("batched tensor, W = inf", SERIES[0]),
               "bins_w": ("batched tensor, W = W*", SERIES[5])}


def pick(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def wnum(w):
    return math.inf if w in ("inf", math.inf) else float(w)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close(fig)


def bars(ax, groups, series, value, ylabel, fmt="{:.2f}"):
    """groups: x categories; series: [(key, label, colour)]; value(group, key) -> float."""
    w = 0.8 / len(series)
    for i, (key, label, col) in enumerate(series):
        xs = [g + (i - (len(series) - 1) / 2) * w for g in range(len(groups))]
        ys = [value(g, key) for g in groups]
        b = ax.bar(xs, ys, w * 0.92, color=col, label=label)
        for rect, y in zip(b, ys):
            ax.annotate(fmt.format(y), (rect.get_x() + rect.get_width() / 2, y), ha="center",
                        va="bottom", fontsize=7, color=TEXT, xytext=(0, 1), textcoords="offset points")
    ax.set_xticks(range(len(groups)))
    ax.set_ylabel(ylabel)


def e1(rows):
    rs = pick(rows, study="E1")
    wls = ["mix1", "mix8"]
    names = {"mix1": "1 material", "mix8": "8 materials, interleaved"}
    series = [(k, *PATH[k]) for k in ("scalar", "fifo", "bins")]
    get = lambda wl, path, m: pick(rs, workload=wl, path=path)[0][m]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    bars(ax[0], wls, series, lambda g, k: get(g, k, "throughput_kcyc"), "requests / kcycle")
    ax[0].set_title("Throughput, saturated source")
    bars(ax[1], wls, series, lambda g, k: get(g, k, "occupancy"), "valid rows / tile rows")
    ax[1].set_title("Tile occupancy")
    for a in ax:
        a.set_xticklabels([names[w] for w in wls])
    ax[0].legend(loc="upper left")
    save(fig, "fig_E1_baselines.png")


def e2(rows):
    rs = pick(rows, study="E2")
    loads = sorted({r["load"] for r in rs}, key=lambda s: (s == "sat", s))
    Bs = sorted({int(r["B"]) for r in rs})
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for i, ld in enumerate(loads):
        pts = sorted(pick(rs, load=ld), key=lambda r: r["B"])
        lab = "saturated" if ld == "sat" else f"load {ld}"
        ax[0].plot([r["B"] for r in pts], [r["throughput_kcyc"] for r in pts], "o-", color=SERIES[i], label=lab)
        ax[1].plot([r["B"] for r in pts], [r["lat_p95"] / 1e3 for r in pts], "o-", color=SERIES[i], label=lab)
    for a in ax:
        a.set_xscale("log", base=2)
        a.set_xticks(Bs, [str(b) for b in Bs])
        a.set_xlabel("batch size B (rows)")
    ax[0].set_ylabel("requests / kcycle")
    ax[0].set_title("Throughput vs batch size")
    ax[1].set_ylabel("P95 latency (kcycles)")
    ax[1].set_title("P95 latency vs batch size")
    ax[0].legend()
    save(fig, "fig_E2_batch_size.png")


def wlabel(w):
    if w == math.inf:
        return "inf"
    return f"{int(w) // 1024}k" if w >= 1024 else str(int(w))


def e3(rows):
    rs = pick(rows, study="E3", path="bins")
    fifo = pick(rows, study="E3", path="fifo")
    loads = sorted({r["load"] for r in rs}, key=lambda s: (s == "sat", s))
    Ws = sorted({wnum(r["W"]) for r in rs})
    xpos = {w: i for i, w in enumerate(Ws)}
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.5))
    for i, ld in enumerate(loads):
        pts = sorted(pick(rs, load=ld), key=lambda r: wnum(r["W"]))
        lab = "saturated" if ld == "sat" else f"load {ld}"
        x = [xpos[wnum(r["W"])] for r in pts]
        ax[0].plot(x, [r["lat_p95"] / 1e3 for r in pts], "o-", color=SERIES[i], label=lab)
        ax[1].plot(x, [r["occupancy"] for r in pts], "o-", color=SERIES[i], label=lab)
        ax[2].plot(x, [r["throughput_kcyc"] for r in pts], "o-", color=SERIES[i], label=lab)
        for f in pick(fifo, load=ld):   # unbatched reference at the same load
            ax[0].axhline(f["lat_p95"] / 1e3, color=SERIES[i], lw=1, ls="--")
    for a in ax:
        a.set_xticks(range(len(Ws)), [wlabel(w) for w in Ws])
        a.set_xlabel("max wait W (cycles)")
    ax[0].set_yscale("log")
    ax[0].set_ylabel("P95 latency (kcycles, log)")
    ax[0].set_title("P95 latency (dashed: unbatched at that load)")
    ax[1].set_ylabel("valid rows / tile rows")
    ax[1].set_title("Tile occupancy")
    ax[2].set_ylabel("requests / kcycle")
    ax[2].set_title("Throughput")
    ax[0].legend(fontsize=7)
    save(fig, "fig_E3_wait_vs_load.png")


def e4(rows):
    rs = pick(rows, study="E4")
    Ss = sorted({int(r["S"]) for r in rs})
    Qs = sorted({int(r["Q"]) for r in rs})
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for i, S in enumerate(Ss):
        pts = sorted(pick(rs, S=float(S)), key=lambda r: r["Q"])
        ax[0].plot([r["Q"] for r in pts], [r["throughput_kcyc"] for r in pts], "o-", color=SERIES[i], label=f"S={S} bins")
        ax[1].plot([r["Q"] for r in pts], [r["lat_p95"] / 1e3 for r in pts], "o-", color=SERIES[i], label=f"S={S} bins")
    for a in ax:
        a.set_xscale("log", base=2)
        a.set_xticks(Qs, [str(q) for q in Qs])
        a.set_xlabel("buffer capacity Q (requests)")
    ax[0].set_ylabel("requests / kcycle")
    ax[0].set_title(f"Throughput at load {rs[0]['load']}")
    ax[1].set_ylabel("P95 latency (kcycles)")
    ax[1].set_title("P95 latency")
    ax[0].legend(fontsize=7)
    save(fig, "fig_E4_capacity.png")


E5_ORDER = ["mix1", "mix2", "mix4", "mix8", "zipf8", "run4", "run16", "run64", "screen8"]


def e5(rows):
    rs = pick(rows, study="E5")
    wls = [w for w in E5_ORDER if pick(rs, workload=w)]
    sat_series = [(k, *SERIES_KEYS[k]) for k in ("fifo", "bins")]
    get = lambda wl, key, ld, m: pick(rs, workload=wl, series=key, load=ld)[0][m]
    loads = sorted({r["load"] for r in rs if r["load"] != "sat"})
    fig, ax = plt.subplots(3, 1, figsize=(10, 8.6))
    bars(ax[0], wls, sat_series, lambda g, k: get(g, k, "sat", "throughput_kcyc"), "requests / kcycle")
    ax[0].set_title("Throughput, saturated source")
    bars(ax[1], wls, sat_series, lambda g, k: get(g, k, "sat", "occupancy"), "valid rows / tile rows")
    ax[1].set_title("Tile occupancy, saturated source")
    if loads:
        ld = loads[0]
        wstar = json.load(open(os.path.join(OUT, "run_manifest.json"))).get("W_star")
        series = [(k, SERIES_KEYS[k][0].replace("W*", wlabel(float(wstar))), SERIES_KEYS[k][1])
                  for k in ("fifo", "bins", "bins_w") if pick(rs, series=k, load=ld)]
        bars(ax[2], wls, series, lambda g, k: get(g, k, ld, "lat_p95") / 1e3, "P95 latency (kcycles)", "{:.0f}")
        ax[2].set_yscale("log")
        ax[2].set_ylim(top=ax[2].get_ylim()[1] * 2.5)   # headroom for the value labels
        ax[2].set_title(f"P95 latency at load {ld} (log scale)")
        ax[2].legend(loc="upper right", fontsize=7)
    for a in ax:
        a.set_xticklabels(wls)
    ax[0].legend(loc="lower right")
    save(fig, "fig_E5_access_patterns.png")


def e6(rows):
    rs = pick(rows, study="E5", load="sat")
    wls = [w for w in E5_ORDER if pick(rs, workload=w)]
    series = [(k, *PATH[k]) for k in ("fifo", "bins")]
    get = lambda wl, path, m: pick(rs, workload=wl, path=path)[0][m]
    fig, ax = plt.subplots(2, 1, figsize=(10, 5.6))
    bars(ax[0], wls, series, lambda g, k: get(g, k, "lsu_weight_B_per_req"), "bytes / request", "{:.0f}")
    ax[0].set_title("Weight bytes loaded by the LSU per request (level 1: what the kernel reads)")
    bars(ax[1], wls, series, lambda g, k: get(g, k, "dram_weight_B_per_req"), "bytes / request", "{:.1f}")
    ax[1].set_title("Weight bytes filled from DRAM per request (level 2: past the caches)")
    for a in ax:
        a.set_xticklabels(wls)
    ax[0].legend(loc="upper right")
    save(fig, "fig_E6_weight_traffic.png")


def table(rows, cols, title):
    head = "| " + " | ".join(c for c, _ in cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = "".join("| " + " | ".join(f(r) for _, f in cols) + " |\n" for r in rows)
    return f"### {title}\n\n{head}{body}\n"


def answer(rows, man):
    """The research question, per load: the best batched setting whose P95 stays within the
    proposal's bound (<= 2x the unbatched tensor P95 at the same rate and mix)."""
    out = ["### Answer: batching gain within the latency bound (E3, 8 interleaved materials)\n",
           "Bound: P95 <= 2x unbatched-tensor P95 at the same arrival rate and mix "
           "(docs/PROPOSAL.md). Best = the lowest-P95 batched point within the bound whose "
           "throughput is within 1% of the best such point.\n",
           "| load | unbatched req/kcyc | unbatched P95 (kcyc) | best W | batched req/kcyc | "
           "throughput gain | batched P95 (kcyc) | P95 ratio | occupancy |",
           "|---|---|---|---|---|---|---|---|---|"]
    e3 = pick(rows, study="E3")
    for ld in sorted({r["load"] for r in e3}, key=lambda s: (s == "sat", s)):
        f = pick(e3, load=ld, path="fifo")
        if not f:
            continue
        f = f[0]
        ok = [r for r in pick(e3, load=ld, path="bins") if r["lat_p95"] <= 2 * f["lat_p95"]]
        if not ok:
            out.append(f"| {ld} | {f['throughput_kcyc']:.3f} | {f['lat_p95'] / 1e3:.1f} | none | | | | | |")
            continue
        # within 1% of the best throughput, take the lowest P95 (throughput ties are noise)
        top = max(r["throughput_kcyc"] for r in ok)
        b = min((r for r in ok if r["throughput_kcyc"] >= 0.99 * top), key=lambda r: r["lat_p95"])
        out.append(f"| {ld} | {f['throughput_kcyc']:.3f} | {f['lat_p95'] / 1e3:.1f} | {b['W']} | "
                   f"{b['throughput_kcyc']:.3f} | {b['throughput_kcyc'] / f['throughput_kcyc']:.2f}x | "
                   f"{b['lat_p95'] / 1e3:.1f} | {b['lat_p95'] / f['lat_p95']:.2f} | {b['occupancy']:.3f} |")
    return "\n".join(out) + "\n"


def e7():
    """Quality and size: reference-decoder PSNR at full resolution (valid for Vortex because
    every Vortex decode is bit-exact) and stored bytes, per hidden width."""
    path = os.path.join(ROOT, "results", "ntc_quality_size.csv")
    if not os.path.exists(path):
        return ""
    rows = list(csv.DictReader(open(path)))
    out = ["### E7 quality and size (1024^2 textures, 8 channels, full-resolution reference decode)\n",
           "| H | mean PSNR all (dB) | albedo | normal | roughness | AO | height | feature bytes | "
           "weight bytes | total bytes | compression vs raw |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for h in sorted({int(r["hidden"]) for r in rows}):
        rs = [r for r in rows if int(r["hidden"]) == h]
        def mean(k):
            vals = [float(r[k]) for r in rs if float(r[k]) < 80]
            return sum(vals) / len(vals)
        r0 = rs[0]
        total = int(r0["feature_bytes"]) + int(r0["weight_bytes"]) + int(r0["table_bytes"])
        out.append(f"| {h} | {mean('psnr_all'):.2f} | {mean('psnr_albedo'):.2f} | {mean('psnr_normal'):.2f} | "
                   f"{mean('psnr_roughness'):.2f} | {mean('psnr_ao'):.2f} | {mean('psnr_height'):.2f} | "
                   f"{int(r0['feature_bytes'])} | {int(r0['weight_bytes'])} | {total} | {float(r0['ratio']):.2f}x |")
    out.append("\nPer-channel means skip values above 80 dB (Metal032's constant AO decodes exactly). "
               "Per-material values: results/ntc_quality_size.csv; 128^2 images decoded on Vortex: "
               "results/phase2_images/.\n")
    return "\n".join(out)


def summary(rows):
    man = json.load(open(os.path.join(OUT, "run_manifest.json")))
    f1 = lambda k, d=2: (lambda r: f"{r.get(k):.{d}f}" if isinstance(r.get(k), float) else str(r.get(k, "")))
    kc = lambda k: (lambda r: f"{r[k] / 1e3:.1f}")
    lab = lambda r: SERIES_KEYS[r["series"]][0].replace("W*", str(man.get("W_star")))
    s = ["# Phase 4 results\n",
         f"Platform: {man['platform']}; H={man['hidden']}; {man['decoder_warps']} decoder warps; "
         f"{man['n']} requests per point; capacity C = {man['capacity_C']} requests/kcycle "
         f"(batched tensor, 8 materials, saturated). Every point decoded bit-exactly and retired "
         f"every request exactly once. repo {man['repo_sha'][:8]}, vortex {man['vortex_sha'][:9]}.\n"]
    common = [("path", lab), ("workload", lambda r: r["workload"]), ("load", lambda r: r["load"]),
              ("req/kcyc", f1("throughput_kcyc", 3)), ("occupancy", f1("occupancy", 3)),
              ("P95 (kcyc)", kc("lat_p95")), ("mean (kcyc)", kc("lat_mean")),
              ("TCU uops/kcyc", f1("tcu_uops_per_kcyc", 1)), ("useful uops/kcyc", f1("tcu_useful_per_kcyc", 1)),
              ("LSU wt B/req", f1("lsu_weight_B_per_req", 0)), ("DRAM wt B/req", f1("dram_weight_B_per_req", 1))]
    s.append(table(pick(rows, study="E1"), common, "E1 baselines"))
    s.append(table(sorted(pick(rows, study="E2"), key=lambda r: (r["load"], r["B"])),
                   [("B", lambda r: str(int(r["B"])))] + common[2:8], "E2 batch size"))
    s.append(answer(rows, man))
    s.append(table(sorted(pick(rows, study="E3"), key=lambda r: (r["load"], r["path"], wnum(r["W"]))),
                   [("path", lambda r: PATH[r["path"]][0]),
                    ("W", lambda r: "-" if r["path"] == "fifo" else str(r["W"]))] + common[2:7] +
                   [("buffer wait (kcyc)", lambda r: f"{r['buf_wait_mean'] / 1e3:.1f}"),
                    ("service (kcyc)", lambda r: f"{r['service_mean'] / 1e3:.1f}")], "E3 wait vs load"))
    s.append(table(sorted(pick(rows, study="E4"), key=lambda r: (r["S"], r["Q"])),
                   [("Q", lambda r: str(int(r["Q"]))), ("S", lambda r: str(int(r["S"])))] + common[3:7] +
                   [("backpressure cyc", lambda r: str(int(r["backpressure_cycles"])))], "E4 capacity"))
    e5r = sorted(pick(rows, study="E5"),
                 key=lambda r: (E5_ORDER.index(r["workload"]), r["load"], r["path"]))
    s.append(table(e5r, common, "E5 access patterns (and E6 weight traffic)"))
    s.append(e7())
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write("\n".join(s))


def main():
    rows = load()
    studies = {r["study"] for r in rows}
    for name, fn in (("E1", e1), ("E2", e2), ("E3", e3), ("E4", e4), ("E5", e5), ("E5", e6)):
        if name in studies:
            fn(rows)
    summary(rows)
    print("figures + summary.md in", OUT)


if __name__ == "__main__":
    main()
