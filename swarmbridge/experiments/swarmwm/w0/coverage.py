"""W0-Coverage: what does a receiver UAV know about ALL cars, and how much do teammates' messages and a learned predictor
add? (review of 4d9add81, section 4.1). UAV3D val only.

Population: every GT car present at frame f (dataset glitch objects excluded), for every receiver UAV i and frame f.
Groups, causal per (i, car, f) and defined from detections only (GT ids are used only to label groups):
  G1 own detection of the car at f;  G2 own live track of the car, missed at f;  G3 own detections of it before f but
  no live track (deleted);  G4 never detected by i up to f, detected by a teammate at or before f
  ("receiver-unobserved, teammate-observed"; UAV3D has no visibility labels, so this is not "occluded");
  G5 no UAV has detected it up to f.
The receiver's knowledge at f = a set of position estimates. Estimates are matched to the population (Hungarian,
threshold 2 m and 4 m): recall per group, localisation error of matched cars, precision of the estimate set.

Arms (receiver side):
  O-KF       own live tracks (causal CV-Kalman tracker of tracks.py, max_miss 2);
  O-KF-mem   + deleted own tracks kept up to 5 s, extrapolated at constant velocity (suppressed near a live own track);
  O-OBJT-mem as O-KF-mem, but coasting and deleted tracks are extrapolated by OBJ-T from their last detected snapshot;
  S-<content>-<policy>-d<D>[-loss30]: own (KF-mem for CV content, OBJT-mem for OBJ-T content) + messages from the
     other 4 UAVs, received D frames late, each (sender -> receiver, frame) packet lost with prob. 0.3 if -loss30.
     content CV  : (p, v) of the sender's KF state;  OBJT: (p, v) least-squares fit of the sender's OBJ-T prediction
                   over the next 0-1 s (the H-A3 A3-1 message).
     policy full : every live track every frame;  et<k>: event-triggered send-on-delta (new track, or the receiver's
                   extrapolation of the last sent message is > k m from the sender's current estimate); no ACKs, so
                   a lost update is not resent until the next trigger.
     The receiver keeps each sender track for up to 5 s after its last message (extrapolated at constant velocity),
     drops it on a delete message, and fuses a received estimate with an existing one within 2.5 m by covariance
     intersection (diagonal covariances).
  Bits: 72 per track message (2 x 16 position, 2 x 16 velocity, 8 track id), 16 per delete, 16 header per packet.
Discovery latency: for every (receiver, car) first detected by a teammate before the receiver, the time from that
first teammate detection to the first frame the receiver's estimate set covers the car (2 m), censored at scene end.
Usage: python -I coverage.py <det root> <timebase.json> <gt npz> <v1.0 root> <train npz (norm)> <objt .pt> <out json>
       [--max_scenes N] [--threads 3]
"""
import argparse
import collections
import json
import math
import os
import sys
import time

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_w0 as W  # noqa: E402
from tracks import KNB, L, NF, load_dets, run_tracker  # noqa: E402

MEM_S = 5.0
GRID = np.round(np.arange(0.0, 6.51, 0.1), 2)
FUSE_M = 2.5
BITS_TRACK, BITS_DEL, BITS_HDR = 72, 16, 16


def snap_features(sn, cur, ii, T, f):
    tr, m, P = sn["tr"], sn["m"], sn["P"]
    hh = tr.hist[:sn["nh"]][-L:]
    H = np.zeros((L, 5))
    for k, e in enumerate(hh[::-1]):
        H[k] = (0.0 if np.isnan(e[1]) else e[1] - m[0], 0.0 if np.isnan(e[2]) else e[2] - m[1], T[f] - e[0], e[3], e[4])
    kf = np.array([m[2], m[3], np.sqrt(P[0, 0]), np.sqrt(P[1, 1]), np.sqrt(P[2, 2]), np.sqrt(P[3, 3]),
                   P[0, 2], P[1, 3], min(sn["age"], 19), sn["miss"], hh[-1][3]])
    pos = np.array([s["m"][:2] for s in cur])
    d = np.linalg.norm(pos - m[:2], axis=1)
    d[ii] = np.inf
    NB = np.zeros((KNB, 5))
    for k, o in enumerate(np.argsort(d)[:KNB]):
        if np.isfinite(d[o]):
            NB[k] = (*(pos[o] - m[:2]), *(cur[o]["m"][2:4]), 1.0)
    return np.concatenate([H.ravel(), kf]), NB


@torch.no_grad()
def learned_grid(net, F, NB, norm):
    """positions offsets (N, G, 2) and Laplace scales (N, G, 2) on GRID (dt = 0 -> zero offset, KF scale)."""
    mF, sF = norm
    N = len(F)
    off = np.zeros((N, len(GRID), 2), np.float32)
    sc = np.zeros((N, len(GRID), 2), np.float32)
    Ft = torch.from_numpy(((F - mF) / sF).astype(np.float32))
    Nt = torch.from_numpy((NB / np.array([20, 20, 5, 5, 1.0])).astype(np.float32))
    v = F[:, L * W.NH:L * W.NH + 2]
    for g, dt in enumerate(GRID):
        if dt == 0:
            sc[:, g] = F[:, L * W.NH + 2:L * W.NH + 4]
            continue
        out = net(Ft, Nt, torch.full((N,), float(dt))).numpy()
        off[:, g] = out[:, :2] + v * dt
        sc[:, g] = np.exp(np.clip(out[:, 2:], -3, 4))
    return off, sc


def interp(tab, dt):
    g = np.clip(dt / 0.1, 0, len(GRID) - 1 - 1e-6)
    i = int(g)
    w = g - i
    return tab[i] * (1 - w) + tab[i + 1] * w


def ci_fuse(a, A, b, B):
    """covariance intersection of two diagonal-covariance estimates (A, B = per-axis variances)."""
    best = None
    for w in np.linspace(0.05, 0.95, 19):
        Pinv = w / A + (1 - w) / B
        P = 1.0 / Pinv
        if best is None or P.sum() < best[1].sum():
            best = (P * (w * a / A + (1 - w) * b / B), P)
    return best


def match(est, gt_xy, thr):
    if not len(est) or not len(gt_xy):
        return np.zeros(len(gt_xy), bool), np.full(len(gt_xy), np.nan), 0
    C = np.linalg.norm(est[:, None] - gt_xy[None], axis=2)
    ri, ci = linear_sum_assignment(np.where(C <= thr, C, 1e6))
    hit = np.zeros(len(gt_xy), bool)
    err = np.full(len(gt_xy), np.nan)
    for r, c in zip(ri, ci):
        if C[r, c] <= thr:
            hit[c], err[c] = True, C[r, c]
    return hit, err, int(hit.sum())


class Scene:
    """per-scene tracker outputs and estimate functions."""

    def __init__(self, name, T, dets, gt_f, net, norm, q, r):
        self.name, self.T = name, T
        self.snaps, self.labels = [], []
        for j in range(5):
            labs = []
            for f in range(NF):
                ids, xy = gt_f[f]
                z = dets[j][f]
                lab = -np.ones(len(z), int)
                if len(z) and len(ids):
                    C = np.linalg.norm(z[:, None, :2] - xy[None], axis=2)
                    ri, ci = linear_sum_assignment(C)
                    for rr, cc in zip(ri, ci):
                        if C[rr, cc] <= 2.0:
                            lab[rr] = ids[cc]
                labs.append(lab)
            sn_all = run_tracker(dets[j], T, q, r)
            for f in range(NF):
                z = dets[j][f]
                for sn in sn_all[f]:
                    e = sn["tr"].hist[sn["nh"] - 1]
                    if e[3] and len(z):
                        k = int(np.argmin(np.linalg.norm(z[:, :2] - np.array(e[1:3]), axis=1)))
                        if labs[f][k] >= 0:
                            sn["tr"].gt = labs[f][k]
                    sn["gt"] = sn["tr"].gt
            self.snaps.append(sn_all)
            self.labels.append(labs)
        # last-detected snapshot of every (uav, track) at every frame, and learned grids for detected snapshots
        self.lastdet = [dict() for _ in range(5)]          # j -> {(tid, f): (snapshot key)}
        keys, Fs, NBs = [], [], []
        self.kfstate = {}
        for j in range(5):
            last = {}
            for f in range(NF):
                cur = self.snaps[j][f]
                for ii, sn in enumerate(cur):
                    tid = sn["tr"].tid
                    det = sn["tr"].hist[sn["nh"] - 1][3] == 1
                    if det:
                        key = (j, tid, f)
                        F, NB = snap_features(sn, cur, ii, T, f)
                        keys.append(key)
                        Fs.append(F)
                        NBs.append(NB)
                        self.kfstate[key] = (sn["m"].copy(), sn["P"].copy(), sn["hits"])
                        last[tid] = key
                self.lastdet[j][f] = dict(last)
        self.key_idx = {k: i for i, k in enumerate(keys)}
        if keys:
            self.off, self.sc = learned_grid(net, np.array(Fs), np.array(NBs), norm)

    def live(self, j, f):
        return {sn["tr"].tid: sn for sn in self.snaps[j][f]}

    def est_track(self, j, tid, f, mode):
        """position, per-axis variance of UAV j's track tid at frame f from its last detected snapshot (<= f)."""
        key = self.lastdet[j][f].get(tid)
        if key is None:
            return None
        m, P, _ = self.kfstate[key]
        dt = self.T[f] - self.T[key[2]]
        if dt > MEM_S:
            return None
        if mode == "cv" or dt == 0:
            var = np.array([P[0, 0] + dt * dt * P[2, 2] + 2 * dt * P[0, 2], P[1, 1] + dt * dt * P[3, 3] + 2 * dt * P[1, 3]])
            return m[:2] + m[2:4] * dt, var + (1.5 ** 2) * dt ** 4 / 4
        i = self.key_idx[key]
        return m[:2] + interp(self.off[i], dt), 2 * interp(self.sc[i], dt) ** 2

    def objt_msg(self, j, tid, f):
        """(p, v) LS fit of the learned prediction over the next 0-1 s from frame f (H-A3 A3-1 content)."""
        key = self.lastdet[j][f].get(tid)
        if key is None:
            return None
        m, _, _ = self.kfstate[key]
        dt0 = self.T[f] - self.T[key[2]]
        if dt0 > MEM_S:
            return None
        i = self.key_idx[key]
        ts = np.linspace(0, 1, 6)
        pts = np.array([m[:2] + interp(self.off[i], dt0 + t) for t in ts])
        X = np.c_[np.ones_like(ts), ts]
        coef, *_ = np.linalg.lstsq(X, pts, rcond=None)
        var = 2 * interp(self.sc[i], dt0) ** 2
        return coef[0], coef[1], var

    def own_estimates(self, i, f, mode, mem):
        """own estimate set: live tracks (+ memory of deleted tracks)."""
        out = []
        live = self.live(i, f)
        livepos = []
        for tid, sn in live.items():
            det = sn["tr"].hist[sn["nh"] - 1][3] == 1
            if det or mode == "cv":
                P = sn["P"]
                p, var = sn["m"][:2].copy(), np.array([P[0, 0], P[1, 1]])
            else:
                e = self.est_track(i, tid, f, mode)
                if e is None:
                    continue
                p, var = e
            out.append((p, var))
            livepos.append(p)
        if mem:
            livepos = np.array(livepos).reshape(-1, 2)
            for tid, key in self.lastdet[i][f].items():
                if tid in live or self.kfstate[key][2] < 2:
                    continue
                e = self.est_track(i, tid, f, mode)
                if e is None:
                    continue
                if len(livepos) and np.min(np.linalg.norm(livepos - e[0], axis=1)) < FUSE_M:
                    continue
                out.append(e)
        return out


def run_arm(S, arm, rng_seed, gt_f, bad_ids, groups):
    """returns per-frame per-receiver evaluation rows and bits."""
    parts = arm.split("-")
    if parts[0] == "O":
        mode = "cv" if parts[1] == "KF" else "learned"
        mem = arm.endswith("mem")
        share = None
    else:
        content, policy, D = parts[1], parts[2], int(parts[3][1:])
        loss = 0.3 if arm.endswith("loss30") else 0.0
        mode = "cv" if content == "CV" else "learned"
        mem = True
        thr = 0.0 if policy == "full" else float(policy[2:])
        share = (content, thr, D, loss)
    T = S.T
    rows = []
    bits = 0
    # sender state per (j -> i): last sent (p, v, t) per sender track; receiver tables per (i <- j)
    sent = collections.defaultdict(dict)
    table = collections.defaultdict(dict)
    inflight = collections.defaultdict(list)            # arrival frame -> list of (i, j, kind, tid, payload)
    for f in range(NF):
        if share:
            content, thr, D, loss = share
            for j in range(5):
                live = S.live(j, f)
                for i in range(5):
                    if i == j:
                        continue
                    pkt = []
                    st = sent[(j, i)]
                    for tid in list(st):
                        if tid not in live:
                            pkt.append(("del", tid, None))
                            del st[tid]
                    for tid, sn in live.items():
                        if sn["hits"] < 2:
                            continue
                        if content == "CV":
                            p, v = sn["m"][:2].copy(), sn["m"][2:4].copy()
                            var = np.array([sn["P"][0, 0], sn["P"][1, 1]])
                        else:
                            msg = S.objt_msg(j, tid, f)
                            if msg is None:
                                continue
                            p, v, var = msg
                        if thr > 0 and tid in st:
                            p0, v0, t0 = st[tid]
                            if np.linalg.norm(p0 + v0 * (T[f] - t0) - p) <= thr:
                                continue
                        st[tid] = (p, v, T[f])
                        pkt.append(("upd", tid, (p, v, var, T[f])))
                    if not pkt:
                        continue
                    bits += BITS_HDR + sum(BITS_TRACK if k == "upd" else BITS_DEL for k, _, _ in pkt)
                    u = np.random.default_rng((rng_seed, f, j, i)).random()
                    if u < loss or f + D >= NF:
                        continue
                    inflight[f + D].append((i, j, pkt))
            for i, j, pkt in inflight.pop(f, []):
                tb = table[(i, j)]
                for kind, tid, pl in pkt:
                    if kind == "del":
                        tb.pop(tid, None)
                    else:
                        tb[tid] = pl
        for i in range(5):
            est = S.own_estimates(i, f, mode, mem)
            if share:
                for j in range(5):
                    if j == i:
                        continue
                    tb = table[(i, j)]
                    for tid in list(tb):
                        p, v, var, t0 = tb[tid]
                        dt = T[f] - t0
                        if dt > MEM_S:
                            del tb[tid]
                            continue
                        x = p + v * dt
                        xv = var + (1.5 ** 2) * dt ** 4 / 4 + (0.5 * dt) ** 2
                        if est:
                            P_ = np.array([e[0] for e in est])
                            d = np.linalg.norm(P_ - x, axis=1)
                            k = int(np.argmin(d))
                            if d[k] < FUSE_M:
                                est[k] = ci_fuse(est[k][0], est[k][1], x, xv)
                                continue
                        est.append((x, xv))
            E = np.array([e[0] for e in est]).reshape(-1, 2)
            ids, xy = gt_f[f]
            keep = np.array([g not in bad_ids for g in ids], bool)
            ids, xy = ids[keep], xy[keep]
            h2, e2, n2 = match(E, xy, 2.0)
            h4, _, n4 = match(E, xy, 4.0)
            rows.append((i, f, ids, groups[(i, f)], h2, e2, h4, len(E), n2, n4))
    return rows, bits


def scene_groups(S, gt_f, bad_ids):
    """causal groups G1..G5 per (receiver i, frame f): array aligned with the filtered GT ids at f."""
    seen = [set() for _ in range(5)]        # GT ids ever detected by UAV j up to f
    out = {}
    first_det = [dict() for _ in range(5)]
    for f in range(NF):
        ids, _ = gt_f[f]
        ids = np.array([g for g in ids if g not in bad_ids], int)
        det_now = []
        for j in range(5):
            dn = set(int(x) for x in S.labels[j][f] if x >= 0)
            det_now.append(dn)
            for g in dn:
                first_det[j].setdefault(g, f)
            seen[j] |= dn
        for i in range(5):
            live_gt = {sn["gt"] for sn in S.snaps[i][f]}
            others = set().union(*[seen[j] for j in range(5) if j != i])
            g = np.full(len(ids), 5, int)
            for k, gid in enumerate(ids):
                if gid in det_now[i]:
                    g[k] = 1
                elif gid in live_gt:
                    g[k] = 2
                elif gid in seen[i]:
                    g[k] = 3
                elif gid in others:
                    g[k] = 4
            out[(i, f)] = g
    return out, first_det


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("det_root"); ap.add_argument("timebase"); ap.add_argument("gt_npz"); ap.add_argument("v1root")
    ap.add_argument("train_npz"); ap.add_argument("model"); ap.add_argument("out")
    ap.add_argument("--max_scenes", type=int, default=0); ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--arms", nargs="+", default=[
        "O-KF", "O-KF-mem", "O-OBJT-mem",
        "S-CV-full-d0", "S-CV-full-d1", "S-CV-full-d1-loss30",
        "S-OBJT-full-d0", "S-OBJT-full-d1", "S-OBJT-full-d2", "S-OBJT-full-d1-loss30",
        "S-OBJT-et1-d1", "S-OBJT-et3-d1", "S-CV-et3-d1"])
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tb = json.load(open(a.timebase))
    scenes = {s["token"]: s for s in json.load(open(f"{a.v1root}/v1.0-trainval/scene.json"))}
    samples = {s["token"]: s for s in json.load(open(f"{a.v1root}/v1.0-trainval/sample.json"))}
    tok2sf = {}
    for sc in scenes.values():
        if sc["name"] not in tb:
            continue
        t, k = sc["first_sample_token"], 0
        while t:
            tok2sf[t] = (sc["name"], k)
            t, k = samples[t]["next"], k + 1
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
    bad = collections.defaultdict(set)
    for (name, inst), fr in gtpos.items():
        if name not in tb:
            continue
        T = tb[name]
        for f in fr:
            if f + 1 in fr and np.linalg.norm(fr[f + 1] - fr[f]) / (T[f + 1] - T[f]) > 30.0:
                bad[name].add(inst)
                break
    import objt_norm
    norm = objt_norm.load(a.model, a.train_npz)      # statistics stored with the model (28/12)
    net = W.make("objt", len(norm[0]))
    net.load_state_dict(torch.load(a.model, map_location="cpu"))
    net.eval()
    names = [n for n in sorted(gt) if n in tb]
    if a.max_scenes:
        names = names[:a.max_scenes]
    D = [load_dets(a.det_root, j, 0.3, tok2sf) for j in range(5)]
    agg = {arm: collections.defaultdict(lambda: np.zeros(6)) for arm in a.arms}   # (group) -> [n, hit2, err2sum, hit4, ...]
    per_scene = {arm: collections.defaultdict(lambda: collections.defaultdict(lambda: np.zeros(4))) for arm in a.arms}
    prec = {arm: np.zeros(3) for arm in a.arms}            # n_est, matched2, matched4
    bits = {arm: 0 for arm in a.arms}
    disc = {arm: [] for arm in a.arms}
    n_frames_rx = 0
    rx_time = 0.0
    t0 = time.time()
    for si, name in enumerate(names):
        T = tb[name]
        S = Scene(name, T, [D[j][name] for j in range(5)], gt[name], net, norm, 1.5, 0.8)
        groups, first_det = scene_groups(S, gt[name], bad[name])
        n_frames_rx += 5 * NF
        rx_time += 5 * (T[NF - 1] - T[0])
        for arm in a.arms:
            rows, b = run_arm(S, arm, si, gt[name], bad[name], groups)
            bits[arm] += b
            known = collections.defaultdict(list)
            for (i, f, ids, grp, h2, e2, h4, ne, n2, n4) in rows:
                prec[arm] += (ne, n2, n4)
                for gg in range(1, 6):
                    sel = grp == gg
                    if not sel.any():
                        continue
                    agg[arm][gg] += (sel.sum(), h2[sel].sum(), np.nansum(e2[sel]), h4[sel].sum(), 0, 0)
                    per_scene[arm][gg][si] += (sel.sum(), h2[sel].sum(), h4[sel].sum(), 0)
                sel = np.ones(len(ids), bool)
                per_scene[arm]["all"][si] += (sel.sum(), h2.sum(), h4.sum(), 0)
                for gid, hit in zip(ids, h2):
                    if hit:
                        known[(i, int(gid))].append(f)
            # discovery latency: cars first detected by a teammate strictly before the receiver
            for i in range(5):
                for gid in set().union(*[first_det[j].keys() for j in range(5) if j != i]):
                    ft = min(first_det[j][gid] for j in range(5) if j != i and gid in first_det[j])
                    fo = first_det[i].get(gid, NF)
                    if ft >= fo or gid in bad[name]:
                        continue
                    fk = [x for x in known.get((i, gid), []) if x >= ft]
                    disc[arm].append((T[min(fk)] - T[ft]) if fk else np.inf)
        print(f"scene {si + 1}/{len(names)} {time.time() - t0:.0f}s", flush=True)
    res = {"scenes": len(names), "arms": {}}
    rng = np.random.default_rng(0)
    for arm in a.arms:
        r = {"groups": {}, "bits_per_uav_frame": bits[arm] / n_frames_rx,
             "kbit_per_uav_s": bits[arm] / rx_time / 1000.0, "precision_2m": prec[arm][1] / max(prec[arm][0], 1),
             "est_per_uav_frame": prec[arm][0] / n_frames_rx}
        for gg in range(1, 6):
            n, h2, es, h4, _, _ = agg[arm][gg]
            r["groups"][f"G{gg}"] = {"n": int(n), "recall_2m": h2 / max(n, 1), "recall_4m": h4 / max(n, 1),
                                     "loc_err_2m": es / max(h2, 1)}
        ps = per_scene[arm]["all"]
        tot = np.array([ps[s] for s in range(len(names))])
        r["recall_all_2m"] = tot[:, 1].sum() / tot[:, 0].sum()
        r["recall_all_4m"] = tot[:, 2].sum() / tot[:, 0].sum()
        d = np.array(disc[arm])
        r["discovery"] = {"n": int(len(d)), "median_s": float(np.median(d)) if len(d) else None,
                          "frac_within_1s": float((d <= 1.0).mean()) if len(d) else None,
                          "frac_within_2s": float((d <= 2.0).mean()) if len(d) else None,
                          "frac_never": float(np.isinf(d).mean()) if len(d) else None}
        res["arms"][arm] = r
    # paired scene-bootstrap CIs of recall differences vs O-KF and vs O-OBJT-mem (per group and all)
    for ref in ("O-KF", "O-OBJT-mem"):
        if ref not in a.arms:
            continue
        for arm in a.arms:
            if arm == ref:
                continue
            res["arms"][arm][f"diff_recall2_vs_{ref}"] = {}
            for gg in ["all", 1, 2, 3, 4]:
                A = np.array([per_scene[arm][gg][s] for s in range(len(names))])
                B = np.array([per_scene[ref][gg][s] for s in range(len(names))])
                if A[:, 0].sum() == 0:
                    continue
                est = A[:, 1].sum() / A[:, 0].sum() - B[:, 1].sum() / B[:, 0].sum()
                bs = []
                for _ in range(2000):
                    k = rng.integers(0, len(names), len(names))
                    if A[k, 0].sum() == 0:
                        continue
                    bs.append(A[k, 1].sum() / A[k, 0].sum() - B[k, 1].sum() / B[k, 0].sum())
                res["arms"][arm][f"diff_recall2_vs_{ref}"][str(gg)] = [float(est), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print(f"{'arm':24s} recall2 all | G1 G2 G3 G4 G5 | loc2 G1 | prec2 | est/frame | bits/uav-frame | disc med, <=1s, never")
    for arm, r in res["arms"].items():
        G = r["groups"]
        dd = r["discovery"]
        print(f"{arm:24s} {r['recall_all_2m']:.3f} | " + " ".join(f"{G[f'G{k}']['recall_2m']:.3f}" for k in range(1, 6)) +
              f" | {G['G1']['loc_err_2m']:.2f} | {r['precision_2m']:.3f} | {r['est_per_uav_frame']:.1f} | {r['bits_per_uav_frame']:.0f} | "
              f"{dd['median_s']}, {dd['frac_within_1s']}, {dd['frac_never']}")


if __name__ == "__main__":
    main()
