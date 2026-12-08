"""W0-lite / H-A3 dataset: causal per-UAV tracks from noisy detections, with GT labels for future positions.

Per scene and UAV j (detections of the fine-tuned per-UAV decoder `agentft{j}`, score >= thr):
  * a causal constant-velocity Kalman tracker on the reconstructed time axis (irregular steps; s0-revision-r1 R6):
    Hungarian association on Mahalanobis distance (chi2 99 %, capped at gate_m), birth from unmatched detections,
    deletion after `max_miss` consecutive misses; the tracker never sees GT;
  * GT is used ONLY for labels: detections are matched to GT objects per frame (Hungarian, <= 2 m); a track takes
    the GT instance of its latest matched detection; targets = that instance's GT positions at every later frame.
Anchors: every (track, frame t) with a GT label and >= 1 later GT frame, including anchors where the track missed its
detection at t (coasting).

Per anchor we store causal features only: the last L frames of track history (detection position relative to the
current KF position, time offset, detected flag, score), the KF state (velocity, covariance), track age, misses, and
the K nearest other tracks of the same UAV (relative KF position and velocity). Targets: GT position minus the
current KF position at each future frame, with the time offset.

Usage: python -I tracks.py <det root> <split> <timebase.json> <gt npz> <v1.0 root> <out.npz> [--q Q --r R]
  <det root> contains agentft{j}/results_nusc.json directly (val) or chunk*/agentft{j}/results_nusc.json (train).
"""
import argparse
import collections
import glob
import json
import os

import numpy as np
from scipy.optimize import linear_sum_assignment

L = 6          # history frames
KNB = 8        # neighbour tracks
NF = 20


def kf_predict(m, P, dt, q):
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    G = np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]]) * q ** 2
    Q = np.zeros((4, 4))
    Q[np.ix_([0, 2], [0, 2])] = G
    Q[np.ix_([1, 3], [1, 3])] = G
    return F @ m, F @ P @ F.T + Q


def kf_update(m, P, z, r):
    H = np.zeros((2, 4))
    H[0, 0] = H[1, 1] = 1
    S = H @ P @ H.T + np.eye(2) * r ** 2
    K = P @ H.T @ np.linalg.inv(S)
    return m + K @ (z - H @ m), (np.eye(4) - K @ H) @ P


class Track:
    __slots__ = ("tid", "m", "P", "hist", "age", "miss", "gt", "hits")

    def __init__(self, tid, z, s, t, r):
        self.tid, self.m = tid, np.array([z[0], z[1], 0.0, 0.0])
        self.P = np.diag([r ** 2, r ** 2, 25.0, 25.0])       # unknown velocity: 5 m/s std
        self.hist = [(t, z[0], z[1], 1, s)]
        self.age, self.miss, self.gt, self.hits = 0, 0, -1, 1


def run_tracker(dets, T, q, r, gate_m=6.0, max_miss=2):
    """dets[f] = (n, 3) x, y, score. Returns per frame: list of (track snapshot) after update."""
    tracks, nid, out = [], 0, []
    for f in range(len(T)):
        if f > 0:
            dt = T[f] - T[f - 1]
            for tr in tracks:
                tr.m, tr.P = kf_predict(tr.m, tr.P, dt, q)
        z = dets[f]
        assigned = {}
        if tracks and len(z):
            C = np.full((len(tracks), len(z)), 1e6)
            for i, tr in enumerate(tracks):
                S = tr.P[:2, :2] + np.eye(2) * r ** 2
                Si = np.linalg.inv(S)
                d = z[:, :2] - tr.m[:2]
                md = np.einsum("ni,ij,nj->n", d, Si, d)
                eu = np.linalg.norm(d, axis=1)
                ok = (md < 9.21) & (eu < gate_m)
                C[i, ok] = md[ok]
            ri, ci = linear_sum_assignment(C)
            for i, c in zip(ri, ci):
                if C[i, c] < 1e6:
                    assigned[i] = c
        used = set(assigned.values())
        for i, tr in enumerate(tracks):
            tr.age += 1
            if i in assigned:
                c = assigned[i]
                tr.m, tr.P = kf_update(tr.m, tr.P, z[c, :2], r)
                tr.hist.append((T[f], z[c, 0], z[c, 1], 1, z[c, 2]))
                tr.miss, tr.hits = 0, tr.hits + 1
            else:
                tr.hist.append((T[f], np.nan, np.nan, 0, 0.0))
                tr.miss += 1
        tracks = [tr for tr in tracks if tr.miss <= max_miss]
        for c in range(len(z)):
            if c not in used:
                tracks.append(Track(nid, z[c, :2], z[c, 2], T[f], r))
                nid += 1
        # causal snapshot of every live track after the frame-f update (hist up to and including f)
        out.append([dict(tr=tr, m=tr.m.copy(), P=tr.P.copy(), age=tr.age, miss=tr.miss, hits=tr.hits,
                         nh=len(tr.hist)) for tr in tracks])
    return out


def load_dets(det_root, j, thr, tok2sf):
    files = sorted(glob.glob(os.path.join(det_root, f"agentft{j}", "results_nusc.json")) +
                   glob.glob(os.path.join(det_root, "chunk*", f"agentft{j}", "results_nusc.json")))
    by = collections.defaultdict(lambda: [np.zeros((0, 3)) for _ in range(NF)])
    for fp in files:
        for tok, boxes in json.load(open(fp))["results"].items():
            if tok not in tok2sf:
                continue
            sc, f = tok2sf[tok]
            a = np.array([(b["translation"][0], b["translation"][1], b["detection_score"]) for b in boxes
                          if b["detection_score"] >= thr]).reshape(-1, 3)
            by[sc][f] = a
    return by


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("det_root"); ap.add_argument("split"); ap.add_argument("timebase"); ap.add_argument("gt_npz")
    ap.add_argument("v1root"); ap.add_argument("out")
    ap.add_argument("--q", type=float, default=1.5); ap.add_argument("--r", type=float, default=0.8)   # grid-tuned on 20 train scenes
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
    gt = collections.defaultdict(dict)                       # scene name -> frame -> (ids, xy)
    for sid in np.unique(g[:, 0]):
        gs = g[g[:, 0] == sid]
        name = f"scene_{int(sid):04d}"
        for f in range(NF):
            m = gs[:, 2] == f
            gt[name][f] = (gs[m, 1].astype(int), gs[m, 3:5])
    gtpos = collections.defaultdict(dict)                    # (scene, inst) -> frame -> xy
    for row in g:
        gtpos[(f"scene_{int(row[0]):04d}", int(row[1]))][int(row[2])] = row[3:5]
    # data cleaning (applied to every method alike): GT objects with any implausible step (> 30 m/s on the
    # reconstructed time axis; 0.5 % of train / 0.7 % of val objects, jumps up to km) are dataset glitches and are
    # excluded as prediction targets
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
    feats, nbrs, tgts, meta = [], [], [], []
    det_err = []
    for j in range(5):
        D = load_dets(a.det_root, j, a.thr, tok2sf)
        for name in names:
            T = tb[name]
            dets = D[name]
            # GT labels for detections, per frame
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
                            det_err.append(C[rr, cc])
                labels.append(lab)
            snaps = run_tracker(dets, T, a.q, a.r)
            for f in range(NF):
                z = dets[f]
                cur = snaps[f]
                for sn in cur:                                  # label update from the frame-f detection (GT only labels)
                    e = sn["tr"].hist[sn["nh"] - 1]
                    if e[3] and len(z):
                        k = int(np.argmin(np.linalg.norm(z[:, :2] - np.array(e[1:3]), axis=1)))
                        if labels[f][k] >= 0:
                            sn["tr"].gt = labels[f][k]
                    sn["gt"] = sn["tr"].gt
                if not cur:
                    continue
                pos = np.array([sn["m"][:2] for sn in cur])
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
                    tg = np.full((NF - 1, 3), np.nan)
                    for k, (ff, xy) in enumerate(fut):
                        tg[k] = (T[ff] - T[f], xy[0] - m[0], xy[1] - m[1])
                    feats.append(np.concatenate([H.ravel(), kf]))
                    nbrs.append(NB)
                    tgts.append(tg)
                    meta.append((int(name.split("_")[1]), j, tr.tid, f, gid))
        print(f"uav {j}: anchors so far {len(feats)}", flush=True)
    de = np.array(det_err)
    np.savez_compressed(a.out, feats=np.array(feats, np.float32), nbrs=np.array(nbrs, np.float32),
                        tgts=np.array(tgts, np.float32), meta=np.array(meta, np.int64),
                        cfg=json.dumps(dict(q=a.q, r=a.r, thr=a.thr, L=L, KNB=KNB, split=a.split)))
    print(json.dumps({"anchors": len(feats), "det_match_err_m": {"p50": float(np.median(de)), "p90": float(np.quantile(de, .9)),
                                                                "mean": float(de.mean())}, "matched_dets": int(de.size)}))


if __name__ == "__main__":
    main()
