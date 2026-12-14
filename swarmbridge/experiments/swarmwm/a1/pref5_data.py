"""A-D transition data (pre-registration 2026-12-15_cisdm/pref-transition-prereg.md section 3).

Splits:
- train: seeds 15,000,000 + e, 200 episodes per (point, family, parameter). Points = the 0d points except the mirror
  hazards (0.03, 0.12), which are held out as a regime combination. Families RFB-J, MYO, EoCR.
- test: seeds 16,000,000 + e, 100 episodes per (point, family, parameter). All 44 0d points plus the held-out regime
  points (R5b1, R5b16 at (0.06, 0.06), (0.24, 0.06), (0.12, 0.03), K 2 / 4 / 6). All families: RFB-J, MYO, EoCR
  (in-distribution policies) and LT, LTB, ROLL1 (held-out policies).
Parameters per family: the 0d pilot-tuned value at the point (held-out regime points: the R5b4 point with the same
hazards and K) plus two values drawn from the family's 0d grid (seeded per split, point, family). ROLL1: the tuned base
only, M = 128 (data generation; the planning study uses M = 256).
Rows: one per (episode, sender, channel, step t = 1 .. T - 1): features FEAT_W at the prediction point of step t (hazard
filter as feature source), target y = 1[true w changed between t - 1 and t], and the hazard filter's belief mass on the
true w after the prediction (pw). Output: npz per (split, point) under OUT (outside git); resumable.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pref4 as P4  # noqa: E402
import pref5 as P5  # noqa: E402
import pref_step0d as D  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
OUT = os.environ.get("PREF5_DATA", "/home/uservutl/work/swarmwm/a1/pref5_data")
SPLITS = {"train": (15_000_000, 200), "test": (16_000_000, 100)}
TRAIN_FAMS = ("RFBJ", "MYO", "EoCR")
HELD_FAMS = ("LT", "LTB", "ROLL1")
FAMS = TRAIN_FAMS + HELD_FAMS
MIRROR = (0.03, 0.12)
HO_REG = [(hz, K, reg, 0.0) for reg in ("R5b1", "R5b16") for hz in [(0.06, 0.06), (0.24, 0.06), (0.12, 0.03)]
          for K in (2, 4, 6)]


def points(split):
    pts = D.points()
    if split == "train":
        return [p for p in pts if p[0] != MIRROR]
    return pts + HO_REG


def tuned_for(pt, tuned):
    hz, K, reg, eps = pt
    if reg in ("R5b1", "R5b16"):
        return tuned[D.pkey((hz, K, "R5b4", eps))]
    return tuned[D.pkey(pt)]


def params(fam, tp, g):
    if fam == "ROLL1":
        return [D.roll_param("ROLL1", tp) | dict(M=128)]
    p0 = tp[fam]["param"]
    if fam == "EoCR":
        grid = P4.EOCR_GRID
        return [p0] + [grid[int(i)] for i in g.integers(0, len(grid), 2)]
    if fam in ("RFBJ", "MYO"):
        return [p0] + [P4.THETAS[int(i)] for i in g.integers(0, len(P4.THETAS), 2)]
    return [tuple(p0)] + [(P4.THETAS_LT[int(g.integers(len(P4.THETAS_LT)))], P4.HS_LT[int(g.integers(len(P4.HS_LT)))])
                          for _ in range(2)]


def job(args):
    split, pt, ip, tuned_all = args
    out = os.path.join(OUT, split, D.pkey(pt) + ".npz")
    if os.path.exists(out):
        return out, 0.0, 0
    t0 = time.time()
    base, ne = SPLITS[split]
    hz, K, reg, eps = pt
    data = P4.make_data(base + np.arange(ne), hz[0], hz[1], reg, eps)
    tp = tuned_for(pt, tuned_all)
    fams = TRAIN_FAMS if split == "train" else FAMS
    cols = dict(X=[], y=[], pw=[], fam=[], prm=[], ep=[], J=[])
    for fi, fam in enumerate(fams):
        g = np.random.default_rng([base, ip, FAMS.index(fam)])
        for pi_, prm in enumerate(params(fam, tp, g)):
            arm = D.SIM_ARM.get(fam, fam)
            o = P5.run_chunked5(data, arm, prm, K, chunk=500, record_w=True)
            w = o["wrec"]
            X = w["X"]                                                   # (T - 1, E, N, 2, F)
            n = X.shape[0] * X.shape[1] * X.shape[2] * X.shape[3]
            cols["X"].append(X.reshape(n, -1))
            cols["y"].append(w["y"].reshape(n))
            cols["pw"].append(w["pw"].reshape(n))
            cols["fam"].append(np.full(n, FAMS.index(fam), np.int8))
            cols["prm"].append(np.full(n, pi_, np.int8))
            cols["ep"].append(np.broadcast_to(np.arange(ne)[None, :, None, None], w["y"].shape).reshape(n)
                              .astype(np.int32))
            cols["J"].append([FAMS.index(fam), pi_, float(o["J"].mean()), float(o["sends"].mean())])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, X=np.concatenate(cols["X"]).astype(np.float32), y=np.concatenate(cols["y"]),
                        pw=np.concatenate(cols["pw"]).astype(np.float32), fam=np.concatenate(cols["fam"]),
                        prm=np.concatenate(cols["prm"]), ep=np.concatenate(cols["ep"]),
                        J=np.array(cols["J"]), feats=np.array(P5.FEAT_W), point=np.array(D.pkey(pt)))
    os.replace(tmp, out)
    return out, time.time() - t0, sum(len(x) for x in cols["y"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=list(SPLITS) + ["both"], default="both")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="first n points only (smoke)")
    a = ap.parse_args()
    tuned = json.load(open(os.path.join(ROOT, "runs", "swarmwm", "a1", "pref", "step0d_pilot.json")))["tuned"]
    jobs = []
    for split in (["train", "test"] if a.split == "both" else [a.split]):
        pts = points(split)
        if a.limit:
            pts = pts[:a.limit]
        jobs += [(split, pt, ip, tuned) for ip, pt in enumerate(pts)]
    t0 = time.time()
    with Pool(a.procs) as pool:
        for i, (out, wall, n) in enumerate(pool.imap_unordered(job, jobs)):
            print(f"{i + 1}/{len(jobs)} {os.path.basename(os.path.dirname(out))}/{os.path.basename(out)} rows={n} "
                  f"{wall:.0f}s total {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
