"""Request workloads for the NTX request buffer (ntc_batch on SimX).

A workload is a request set plus an arrival trace:
  <export>/vec_<name>_req.bin, _exp.bin   uint32 (material, u, v) per request + the reference
                                          decoder's uint8[8] outputs (what ntc_batch checks)
  <export>/trace_<name>_<arrival>.bin     uint32 (arrival cycle, request index, decoder id),
                                          in arrival order, request i arriving i-th

Request sets (material sequence in arrival order):
  uniform  materials drawn uniformly from the first M
  zipf     materials drawn with P(k) ~ 1 / (k+1)^s
  runs     like uniform/zipf, but each draw repeats for `run` consecutive requests
  screen   a raster scan of a screen whose pixels are covered by material regions
           (a material-ID map: random axis-aligned rectangles over a background)
Arrivals: "sat" (everything at cycle 0, a saturated source) or open-loop Poisson at a rate
in requests per kilocycle ("r<rate>").

  python -m workloads.gen data/export/h32 --name mix8 --n 2048 --materials 8 [--dist zipf --s 1.0]
         [--run 1] [--screen] --arrivals sat r20 r40
"""

import argparse
import os
import zlib

import numpy as np

from ntc.atlas import ONE, pixel_local_uv
from ntc.reference import ReferenceDecoder


def material_sequence(rng, n, materials, dist="uniform", s=1.0, run=1):
    if dist == "uniform":
        p = np.full(materials, 1.0 / materials)
    elif dist == "zipf":
        p = 1.0 / np.arange(1, materials + 1) ** s
        p /= p.sum()
    else:
        raise ValueError(dist)
    draws = rng.choice(materials, size=(n + run - 1) // run, p=p)
    return np.repeat(draws, run)[:n]


def screen_sequence(rng, n, materials, rects=None):
    """Raster scan of a square screen of >= n pixels covered by material rectangles."""
    side = int(np.ceil(np.sqrt(n)))
    mat = np.zeros((side, side), dtype=np.int64)
    rects = rects or 3 * materials
    for _ in range(rects):
        w, h = rng.integers(side // 8, side // 2 + 1, 2)
        x, y = rng.integers(0, side - w + 1), rng.integers(0, side - h + 1)
        mat[y:y + h, x:x + w] = rng.integers(0, materials)
    log = int(np.ceil(np.log2(side)))
    yy, xx = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
    u, v = pixel_local_uv(xx.ravel(), yy.ravel(), log)   # textures repeat across the screen
    return mat.ravel()[:n], u[:n], v[:n]


def arrivals(rng, n, spec):
    if spec == "sat":
        return np.zeros(n, dtype=np.int64)
    assert spec.startswith("r"), spec
    rate = float(spec[1:]) / 1000.0                    # requests per cycle
    gaps = rng.exponential(1.0 / rate, n)
    return np.floor(np.cumsum(gaps) - gaps[0]).astype(np.int64)


def write_workload(export, name, material, u, v, arrival_specs, seed=0, decoder=None):
    ref = ReferenceDecoder(export)
    material = np.asarray(material, dtype=np.int64)
    assert material.max() < ref.layout.num_materials
    req = np.stack([material, u, v], axis=1).astype("<u4")
    req.tofile(os.path.join(export, f"vec_{name}_req.bin"))
    ref.decode(material, u, v).astype(np.uint8).tofile(os.path.join(export, f"vec_{name}_exp.bin"))
    decoder = material if decoder is None else np.asarray(decoder)
    paths = []
    for spec in arrival_specs:
        rng = np.random.default_rng([seed, zlib.crc32(spec.encode())])  # stable across runs
        arr = arrivals(rng, len(req), spec)
        trace = np.stack([arr, np.arange(len(req)), decoder], axis=1).astype("<u4")
        path = os.path.join(export, f"trace_{name}_{spec}.bin")
        trace.tofile(path)
        paths.append(path)
    return paths


def make(export, name, n, materials, dist="uniform", s=1.0, run=1, screen=False,
         arrival_specs=("sat",), seed=0):
    rng = np.random.default_rng(seed)
    if screen:
        material, u, v = screen_sequence(rng, n, materials)
    else:
        material = material_sequence(rng, n, materials, dist, s, run)
        u = rng.integers(0, ONE, n)
        v = rng.integers(0, ONE, n)
    return write_workload(export, name, material, u, v, arrival_specs, seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--materials", type=int, default=8)
    ap.add_argument("--dist", default="uniform", choices=["uniform", "zipf"])
    ap.add_argument("--s", type=float, default=1.0)
    ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--arrivals", nargs="+", default=["sat"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for p in make(a.export, a.name, a.n, a.materials, a.dist, a.s, a.run, a.screen, a.arrivals, a.seed):
        print(p)


if __name__ == "__main__":
    main()
