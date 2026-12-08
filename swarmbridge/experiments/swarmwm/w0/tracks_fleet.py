"""W0-X dataset: the W0-lite anchors plus FLEET neighbours (tracks of the other 4 UAVs), for the cross-UAV context test.

Same tracker, labels, cleaning and anchor rule as tracks.py (identical anchor set). Extra per anchor (scene, UAV j,
frame f): the KNBF nearest tracks of the OTHER UAVs' causal trackers, as a receiver would hold them if every other UAV
sent its whole track list and it arrived after D frames (D = 0, 1, 2): the receiver extrapolates each received
track state from frame f-D to T[f] with its own velocity (constant velocity), and stores
  (dx, dy, vx, vy, age_s, mask)   relative to the ego KF position at f,
plus, per token, the source UAV (for loss masks) and the source track's GT id (diagnostic only: lets the trainer
mask tokens that are the SAME physical car seen by another UAV, to separate context from a second measurement).
A message sent at frame f-D carries tracks causal at f-D, so the D-variants are causal by construction.

Usage: python -I tracks_fleet.py <det root> <split> <timebase.json> <gt npz> <v1.0 root> <out.npz> [--q --r --thr --max_scenes]
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tracks import KNB, L, NF, load_dets, run_tracker  # noqa: E402

KNBF = 8
DELAYS = (0, 1, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("det_root"); ap.add_argument("split"); ap.add_argument("timebase"); ap.add_argument("gt_npz")
    ap.add_argument("v1root"); ap.add_argument("out")
    ap.add_argument("--q", type=float, default=1.5); ap.add_argument("--r", type=float, default=0.8)
    ap.add_argument("--thr", type=float, default=0.3); ap.add_argument("--max_scenes", type=int, default=0)
    a = ap.parse_args()
    tb = json.load(open(a.timebase))
    scenes = {s["token"]: s for s in json.load(open(f"{a.v1root}/v1.0-trainval/scene.json"))}
    samples = {s["token"]: s for s in json.load(open(f"{a.v1root}/v1.0-trainval/sample.json"))}
    tok2sf = {}
    for sc in scenes.values():
        if sc["name"] not in tb:
            continue
        t, i = sc["first_sample_token"], 0
        while t:
            tok2sf[t] = (sc["name"], i)
            t, i = samples[t]["next"], i + 1
    g = np.load(a.gt_npz)["a"]
    gt = collections.defaultdict(dict)
    for sid in np.unique(g[:, 0]):
        gs = g[g[:, 0] == sid]
        name = f"scene_{int(sid):04d}"
        for f in range(NF):
            m = gs[:, 2] == f
            gt[name][f] = (gs[m, 1].astype(int), gs[m, 3:5])
    gtpos = collections.defaultdict(dict)
    for row in g:
        gtpos[(f"scene_{int(row[0]):04d}", int(row[1]))][int(row[2])] = row[3:5]
    bad = set()
    for (name, inst), fr in gtpos.items():
        if name not in tb:
            continue
        T = tb[name]
        for f in fr:
            if f + 1 in fr and np.linalg.norm(fr[f + 1] - fr[f]) / (T[f + 1] - T[f]) > 30.0:
                bad.add((name, inst))
                break
    print(f"excluded glitch objects: {len(bad)}", flush=True)
    names = [n for n in sorted(gt) if n in tb]
    if a.max_scenes:
        names = names[:a.max_scenes]
    D = [load_dets(a.det_root, j, a.thr, tok2sf) for j in range(5)]
    feats, nbrs, fnb, fsrc, fgid, tgts, meta = [], [], [], [], [], [], []
    for si, name in enumerate(names):
        T = tb[name]
        snaps_all, gids_all = [], []
        for j in range(5):
            dets = D[j][name]
            labels = []
            for f in range(NF):
                ids, xy = gt[name][f]
                z = dets[f]
                lab = -np.ones(len(z), int)
                if len(z) and len(ids):
                    C = np.linalg.norm(z[:, None, :2] - xy[None], axis=2)
                    ri, ci = linear_sum_assignment(C)
                    for rr, cc in zip(ri, ci):
                        if C[rr, cc] <= 2.0:
                            lab[rr] = ids[cc]
                labels.append(lab)
            snaps = run_tracker(dets, T, a.q, a.r)
            for f in range(NF):                                  # label update, exactly as tracks.py
                z = dets[f]
                for sn in snaps[f]:
                    e = sn["tr"].hist[sn["nh"] - 1]
                    if e[3] and len(z):
                        k = int(np.argmin(np.linalg.norm(z[:, :2] - np.array(e[1:3]), axis=1)))
                        if labels[f][k] >= 0:
                            sn["tr"].gt = labels[f][k]
                    sn["gt"] = sn["tr"].gt
            snaps_all.append(snaps)
        for j in range(5):
            snaps = snaps_all[j]
            for f in range(NF):
                cur = snaps[f]
                if not cur:
                    continue
                pos = np.array([sn["m"][:2] for sn in cur])
                # fleet states per delay: other UAVs' snapshots at f-D, extrapolated to T[f]
                fleet = {}
                for Dd in DELAYS:
                    fs = f - Dd
                    rows = []
                    if fs >= 0:
                        age = T[f] - T[fs]
                        for jj in range(5):
                            if jj == j:
                                continue
                            for sn in snaps_all[jj][fs]:
                                if sn["hits"] < 2:               # same confirmation rule as anchors
                                    continue
                                m = sn["m"]
                                rows.append((m[0] + m[2] * age, m[1] + m[3] * age, m[2], m[3], age, jj, sn["gt"]))
                    fleet[Dd] = np.array(rows).reshape(-1, 7)
                for ii, sn in enumerate(cur):
                    tr, m, P, gid = sn["tr"], sn["m"], sn["P"], sn["gt"]
                    if gid < 0 or sn["hits"] < 2 or (name, gid) in bad:
                        continue
                    fut = [(ff, gtpos[(name, gid)][ff]) for ff in range(f + 1, NF) if ff in gtpos[(name, gid)]]
                    if not fut:
                        continue
                    hh = tr.hist[:sn["nh"]][-L:]
                    H = np.zeros((L, 5))
                    for k, e in enumerate(hh[::-1]):
                        H[k] = (0.0 if np.isnan(e[1]) else e[1] - m[0], 0.0 if np.isnan(e[2]) else e[2] - m[1],
                                T[f] - e[0], e[3], e[4])
                    kf = np.array([m[2], m[3], np.sqrt(P[0, 0]), np.sqrt(P[1, 1]), np.sqrt(P[2, 2]), np.sqrt(P[3, 3]),
                                   P[0, 2], P[1, 3], min(sn["age"], 19), sn["miss"], hh[-1][3]])
                    d = np.linalg.norm(pos - m[:2], axis=1)
                    d[ii] = np.inf
                    order = np.argsort(d)[:KNB]
                    NB = np.zeros((KNB, 5))
                    for k, o in enumerate(order):
                        if np.isfinite(d[o]):
                            NB[k] = (*(pos[o] - m[:2]), *(cur[o]["m"][2:4]), 1.0)
                    FN = np.zeros((len(DELAYS), KNBF, 6), np.float32)
                    FS = -np.ones((len(DELAYS), KNBF), np.int8)
                    FG = -np.ones((len(DELAYS), KNBF), np.int32)
                    for di, Dd in enumerate(DELAYS):
                        R = fleet[Dd]
                        if not len(R):
                            continue
                        dd = np.linalg.norm(R[:, :2] - m[:2], axis=1)
                        for k, o in enumerate(np.argsort(dd)[:KNBF]):
                            FN[di, k] = (R[o, 0] - m[0], R[o, 1] - m[1], R[o, 2], R[o, 3], R[o, 4], 1.0)
                            FS[di, k] = int(R[o, 5])
                            FG[di, k] = int(R[o, 6])
                    tg = np.full((NF - 1, 3), np.nan)
                    for k, (ff, xy) in enumerate(fut):
                        tg[k] = (T[ff] - T[f], xy[0] - m[0], xy[1] - m[1])
                    feats.append(np.concatenate([H.ravel(), kf]))
                    nbrs.append(NB)
                    fnb.append(FN)
                    fsrc.append(FS)
                    fgid.append(FG)
                    tgts.append(tg)
                    meta.append((int(name.split("_")[1]), j, tr.tid, f, gid))
        if si % 10 == 0:
            print(f"scene {si + 1}/{len(names)}: anchors so far {len(feats)}", flush=True)
    np.savez_compressed(a.out, feats=np.array(feats, np.float32), nbrs=np.array(nbrs, np.float32),
                        fnb=np.array(fnb, np.float32), fsrc=np.array(fsrc, np.int8), fgid=np.array(fgid, np.int32),
                        tgts=np.array(tgts, np.float32), meta=np.array(meta, np.int64),
                        cfg=json.dumps(dict(q=a.q, r=a.r, thr=a.thr, L=L, KNB=KNB, KNBF=KNBF, DELAYS=DELAYS,
                                            split=a.split)))
    print(f"done: {len(feats)} anchors", flush=True)


if __name__ == "__main__":
    main()
