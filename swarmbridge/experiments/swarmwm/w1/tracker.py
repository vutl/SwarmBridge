"""G-W2: causal per-UAV tracker (the W0 CV-Kalman tracker of w0/tracks.py) with hooks for a learned motion predictor.

The association / update / birth / deletion logic is exactly `w0.tracks.run_tracker` (q 1.5, r 0.8, chi2 99 % gate
capped at 6 m, Hungarian, birth from every unmatched detection, deletion after `max_miss` consecutive misses).
Two optional uses of a learned predictor (never as a Kalman measurement, so nothing is double-counted):
  * coast='learned'  : while a confirmed track misses detections, its OUTPUT position is the learned prediction from
                       its last detected state (anchor) at horizon dt = t - t_anchor;
  * assoc='learned_kf' / 'learned_lap' : the association gate and cost are centred on the learned prediction from the
                       anchor (instead of the KF prediction), with the KF predicted covariance ('learned_kf') or the
                       model's Laplace scale ('learned_lap', S = diag(2 (c b)^2) + r^2 I, c = calibration factor).
The Kalman filter itself (predict/update with the detection) is unchanged in every arm.
The learned models were trained on anchors with >= 2 hits (w0/tracks.py); tracks whose last detection came with
hits < 2 fall back to the KF in every use.

Output modes: 'full' = every live track every frame (coasting frames included, confirmed tracks only, i.e. hits >= 2);
'det' = only tracks updated (or born) at this frame (PubTracker convention; the official evaluator then fills gaps
by its own non-causal interpolation).
Output box: KF position after update (detected) or the coasting prediction; z, size, rotation and score of the
track's last detection; velocity = KF velocity (not scored by the evaluator).
"""
import os
import sys
import time

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "w0"))
from tracks import kf_predict, kf_update, L, KNB  # noqa: E402

NH, NKF = 5, 11


class Predictor:
    """Wraps a trained W0 model (train_w0.make): position offset from the anchor KF position + Laplace scale."""

    def __init__(self, arm, path, mF, sF, sN, threads=1):
        from train_w0 import make
        torch.set_num_threads(threads)
        self.net = make(arm, len(mF))
        self.net.load_state_dict(torch.load(path, map_location="cpu"))
        self.net.eval()
        self.mF, self.sF, self.sN = mF.astype(np.float32), sF.astype(np.float32), sN.astype(np.float32)
        self.arm = arm

    @torch.no_grad()
    def __call__(self, F, NB, dt):
        F = np.asarray(F, np.float32)
        out = self.net(torch.from_numpy((F - self.mF) / self.sF), torch.from_numpy(np.asarray(NB, np.float32) / self.sN),
                       torch.from_numpy(np.asarray(dt, np.float32))).numpy()
        mu = out[:, :2] + F[:, L * NH:L * NH + 2] * np.asarray(dt, np.float32)[:, None]
        b = np.exp(np.clip(out[:, 2:], -3, 4))
        return mu, b


class Trk:
    __slots__ = ("tid", "m", "P", "hist", "age", "miss", "hits", "box", "anchor")

    def __init__(self, tid, d, t, r):
        self.tid, self.m = tid, np.array([d[0], d[1], 0.0, 0.0])
        self.P = np.diag([r ** 2, r ** 2, 25.0, 25.0])
        self.hist = [(t, d[0], d[1], 1, d[2])]
        self.age, self.miss, self.hits = 0, 0, 1
        self.box = d                     # last detection row: x, y, score, z, w, l, h, qw, qx, qy, qz
        self.anchor = None               # (F, NB, m at anchor, t_anchor) when hits >= 2 at the last detection


def anchor_feats(tr, Tf, live, ii, pos):
    """w0/tracks.py feature vector of track `tr` at its current frame (after update), neighbours from `live`."""
    m, P = tr.m, tr.P
    hh = tr.hist[-L:]
    H = np.zeros((L, NH))
    for k, e in enumerate(hh[::-1]):
        H[k] = (0.0 if np.isnan(e[1]) else e[1] - m[0], 0.0 if np.isnan(e[2]) else e[2] - m[1], Tf - e[0], e[3], e[4])
    kf = np.array([m[2], m[3], np.sqrt(P[0, 0]), np.sqrt(P[1, 1]), np.sqrt(P[2, 2]), np.sqrt(P[3, 3]),
                   P[0, 2], P[1, 3], min(tr.age, 19), tr.miss, hh[-1][3]])
    d = np.linalg.norm(pos - m[:2], axis=1)
    d[ii] = np.inf
    order = np.argsort(d)[:KNB]
    NB = np.zeros((KNB, 5))
    for k, o in enumerate(order):
        if np.isfinite(d[o]):
            NB[k] = (*(pos[o] - m[:2]), *(live[o].m[2:4]), 1.0)
    return np.concatenate([H.ravel(), kf]), NB


def run(dets, T, q=1.5, r=0.8, gate_m=6.0, max_miss=2, coast="kf", assoc="kf", out_mode="full",
        predictor=None, lap_c=1.0, min_hits_out=2):
    """dets[f]: (n, 11) rows x, y, score, z, w, l, h, qw, qx, qy, qz. Returns (frames, stats):
    frames[f] = list of dicts(tid, x, y, z, vx, vy, size, rot, score, coast); stats = timing and counters."""
    need_pred = coast == "learned" or assoc.startswith("learned")
    if need_pred:
        assert predictor is not None
    tracks, nid, frames = [], 0, []
    t_step = []
    n_pred_calls = 0
    for f in range(len(T)):
        t0 = time.perf_counter()
        if f > 0:
            dt = T[f] - T[f - 1]
            for tr in tracks:
                tr.m, tr.P = kf_predict(tr.m, tr.P, dt, q)
        # learned predictions from each track's anchor at the current time (one batched call per frame):
        # for learned association every anchored track, for learned coasting only the tracks that missed (below)
        def predict(idx):
            if not idx:
                return {}
            Fa = np.stack([tracks[i].anchor[0] for i in idx])
            NBa = np.stack([tracks[i].anchor[1] for i in idx])
            dta = np.array([T[f] - tracks[i].anchor[3] for i in idx])
            mu, b = predictor(Fa, NBa, dta)
            return {i: (tracks[i].anchor[2][:2] + mu[k], b[k]) for k, i in enumerate(idx)}
        lp = {}
        if assoc.startswith("learned") and tracks:
            lp = predict([i for i, tr in enumerate(tracks) if tr.anchor is not None])
            n_pred_calls += 1
        z = dets[f]
        assigned = {}
        if tracks and len(z):
            C = np.full((len(tracks), len(z)), 1e6)
            for i, tr in enumerate(tracks):
                if assoc.startswith("learned") and i in lp:
                    c = lp[i][0]
                    if assoc == "learned_lap":
                        bb = lap_c * lp[i][1]
                        S = np.diag(2 * bb ** 2) + np.eye(2) * r ** 2
                    else:
                        S = tr.P[:2, :2] + np.eye(2) * r ** 2
                else:
                    c = tr.m[:2]
                    S = tr.P[:2, :2] + np.eye(2) * r ** 2
                Si = np.linalg.inv(S)
                d = z[:, :2] - c
                md = np.einsum("ni,ij,nj->n", d, Si, d)
                eu = np.linalg.norm(d, axis=1)
                ok = (md < 9.21) & (eu < gate_m)
                C[i, ok] = md[ok]
            ri, ci = linear_sum_assignment(C)
            for i, c in zip(ri, ci):
                if C[i, c] < 1e6:
                    assigned[i] = c
        used = set(assigned.values())
        if coast == "learned" and not assoc.startswith("learned") and tracks:
            lp = predict([i for i, tr in enumerate(tracks) if tr.anchor is not None and i not in assigned])
            n_pred_calls += 1
        coast_pos = {}
        for i, tr in enumerate(tracks):
            tr.age += 1
            if i in assigned:
                c = assigned[i]
                tr.m, tr.P = kf_update(tr.m, tr.P, z[c, :2], r)
                tr.hist.append((T[f], z[c, 0], z[c, 1], 1, z[c, 2]))
                tr.miss, tr.hits = 0, tr.hits + 1
                tr.box = z[c]
            else:
                tr.hist.append((T[f], np.nan, np.nan, 0, 0.0))
                tr.miss += 1
                if coast == "learned" and i in lp:
                    coast_pos[tr.tid] = lp[i][0]
        tracks = [tr for tr in tracks if tr.miss <= max_miss]
        for c in range(len(z)):
            if c not in used:
                tracks.append(Trk(nid, z[c], T[f], r))
                nid += 1
        # anchors for tracks detected at f (features use the post-update snapshot of all live tracks, as in W0)
        if need_pred and tracks:
            pos = np.array([tr.m[:2] for tr in tracks])
            for ii, tr in enumerate(tracks):
                if tr.miss == 0:                       # detected (updated or born) at f
                    if tr.hits >= 2:
                        Fv, NB = anchor_feats(tr, T[f], tracks, ii, pos)
                        tr.anchor = (Fv, NB, tr.m.copy(), T[f])
                    else:
                        tr.anchor = None
        out = []
        for tr in tracks:
            det_now = tr.miss == 0
            if not det_now:
                if out_mode == "det" or tr.hits < min_hits_out:
                    continue
            if det_now:
                xy, is_coast = tr.m[:2], False
            else:
                xy, is_coast = coast_pos.get(tr.tid, tr.m[:2]), True
            bx = tr.box
            out.append(dict(tid=tr.tid, x=float(xy[0]), y=float(xy[1]), z=float(bx[3]), vx=float(tr.m[2]), vy=float(tr.m[3]),
                            size=[float(v) for v in bx[4:7]], rot=[float(v) for v in bx[7:11]], score=float(bx[2]),
                            coast=bool(is_coast)))
        frames.append(out)
        t_step.append(time.perf_counter() - t0)
    return frames, {"step_s": t_step, "n_tracks": nid, "pred_calls": n_pred_calls}
