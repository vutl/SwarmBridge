"""ISWM-lite selection arms on the coverage2 harness (UAV3D val). Design: reports/phases/2026-12-07_swarmwm/iswm-lite-design.md

Arms  Q<n>-<delay>-N<cap>[-t<thr>]   (content OBJT, receiver memory OBJT, association + CI fusion, OOSM-aware)
  Q0 periodic        score = frames since last sent to i (never sent = inf); top-N stalest per link and frame
  Q1 event-trigger   score = |receiver's extrapolation of last sent - current quantised estimate| (new = inf), thr m
  Q2 DHD-style       score = 1 - I_i(k): I_i(k) = 1 if a track in i's latest reports (received by j, extrapolated)
                     lies within the association gate of k; ties broken by staleness
  Q3 DEC-COMM-like   score = Mahalanobis^2 between j's estimate and j's simulation of i's belief (last sent message
                     extrapolated, or i's own reported track, whichever is closer); thr in chi2 units
  Q4 classical ledger score = P(i lacks k at arrival) = (1 - I_i(k)) * P(|err of i's extrapolation of last sent| > 2 m
                     at f + D_hat), err ~ N(delta, var growth); never sent -> 1 - I_i(k)
  Q7 oracle current  score = 1 if i's latest fused set (frame f-1) has no estimate within 2 m of the car (GT)
  Q8 oracle future   score = 1 if, without this message, i would have no estimate within 2 m of the car at f + D
                     (own set at f + D, plus everything already received or in flight, extrapolated; no fusion)
Q2-Q4 use only sender-side causal information: j's tracks, j's send log to i, and what j received from i.
Q7/Q8 use GT and the true receiver state (privileged knowledge oracles); a false sender track (no GT id) is judged by
its own (extrapolated) position. Q7g/Q8g additionally drop false tracks using GT (knowledge + track-quality oracle).
N = per-link per-frame cap on track updates (inf = no cap); the cap is the rate knob for the Pareto frontiers.
"""
import collections
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coverage2 as C2  # noqa: E402

C = C2.C
NF = C2.NF
DEF_THR = {"Q0": 0.0, "Q1": 1.0, "Q2": 0.5, "Q3": C2.CHI2_99, "Q4": 0.5, "Q7": 0.5, "Q8": 0.5, "Q7g": 0.5, "Q8g": 0.5,
           "Q0g": 0.0, "Q1g": 1.0, "Q1r": 1.0, "Q7p": 0.5, "Q7x": 0.5, "Q7xg": 0.5, "Q8c": 0.0, "Q8x": 0.5, "Q8xg": 0.5,
           "Lq": 0.02, "Lqc": 0.02, "Lu": 0.02, "Lcf": 0.02, "Lc0": 0.0, "L3c": C2.CHI2_99}
LEARNED = ("Lq", "Lqc", "Lu", "Lc0", "L3c", "Lcf")
FP_BITS = 72          # receiver footprint summary broadcast: centroid 2x12 b, covariance 3x12 b, track count 12 b
FEAT_NAMES = ["hits", "age_fr", "miss_fr", "det_score", "log_objt_var", "log_kf_tr", "speed", "n_own_10m", "n_own_30m",
              "ever_sent", "fr_since_sent", "q1_dev", "log_q3_d2", "q2_gated", "d_rep_min", "age_rep_near", "n_rep",
              "t_since_rx", "n_other_near", "d_hat", "f_cap",
              "fp_dm", "fp_dc", "fp_n"]   # receiver footprint summary features (charged FP_BITS per link-frame when used)
_HEADS = {}


def heads():
    """learned Q/C/U heads (npz from qc_train.py): keys mu, sd, <kind>_<head>_W<k>/_b<k> (k = layer)."""
    if not _HEADS and os.environ.get("ISWM_HEADS"):
        for fn in os.environ["ISWM_HEADS"].split(","):     # several head files may be merged (distinct kinds)
            z = np.load(fn)
            _HEADS.update({k: z[k] for k in z.files})
    return _HEADS


def head_prob(kind, h, x):
    H = heads()
    if f"{kind}_mu" in H:                                    # per-kind normalisation and feature subset (qc_train2)
        a = (x[H[f"{kind}_feat_idx"]] - H[f"{kind}_mu"]) / H[f"{kind}_sd"]
    else:                                                    # qc_train r0/r1 files: global mu/sd on the first 21
        a = (x[:21] - H["mu"]) / H["sd"]
    k = 0
    while f"{kind}_{h}_W{k}" in H:
        a = a @ H[f"{kind}_{h}_W{k}"] + H[f"{kind}_{h}_b{k}"]
        if f"{kind}_{h}_W{k + 1}" in H:
            a = np.maximum(a, 0.0)
        k += 1
    return float(1.0 / (1.0 + np.exp(-a.reshape(-1)[0])))
FRAME_S = 0.42

# keep the GT per frame on the scene object (Q7/Q8 only)
_orig_init = C.Scene.__init__


def _init(self, name, T, dets, gt_f, *a, **k):
    _orig_init(self, name, T, dets, gt_f, *a, **k)
    self.gt_f = gt_f


C.Scene.__init__ = _init


def parse_q(arm):
    p = arm.split("-")
    cfg = dict(q=p[0], delay=p[1], cap=math.inf, thr=DEF_THR[p[0]], refresh=5, ro=False, model="mlp")
    for x in p[2:]:
        if x == "ro":
            cfg["ro"] = True
        elif x.startswith("m"):
            cfg["model"] = x[1:]
        elif x.startswith("r"):
            cfg["refresh"] = int(x[1:])
        elif x.startswith("N"):
            cfg["cap"] = math.inf if x[1:] == "inf" else int(x[1:])
        elif x.startswith("t"):
            cfg["thr"] = float(x[1:])
    return cfg


def gt_pos(S, f, gid):
    ids, xy = S.gt_f[f]
    m = np.where(ids == gid)[0]
    return xy[m[0]] if len(m) else None


def covers(points, x, r=2.0):
    return len(points) > 0 and float(np.min(np.linalg.norm(np.asarray(points) - x, axis=1))) <= r


def run_arm_q(S, arm, seed):
    cfg = parse_q(arm)
    q = cfg["q"]
    T = S.T
    out = {"frames": [], "bits": 0, "id_collisions": 0, "n_pkts": 0, "n_upd": 0, "n_useful": 0}
    sent = collections.defaultdict(dict)                 # (j, i) -> tid -> (pq, vq, t, f)
    table = collections.defaultdict(dict)                # (receiver, sender) -> tid -> (p, v, var, t)
    inflight = collections.defaultdict(list)
    last_est = {}                                        # receiver -> fused set at the previous frame
    last_rx = {}                                         # (receiver, sender) -> time of the last packet received
    log_frac = float(os.environ.get("ISWM_LOG_FRAC", "0"))
    need_feat = log_frac > 0 or q in LEARNED
    if log_frac > 0:
        out["log"] = []
    own_cache = {}

    def own(i, f):
        if (i, f) not in own_cache:
            own_cache[(i, f)] = C2.own_set(S, i, f, "OBJT")
        return own_cache[(i, f)]

    def reports_from(j, i, f):
        """what j has received from i, extrapolated to frame f: list of (pos, var)."""
        res = []
        for tid, (p, v, var, t0) in table[(j, i)].items():
            dt = T[f] - t0
            if dt <= C2.MEM_S:
                res.append((p + v * dt, var + (1.5 ** 2) * dt ** 4 / 4 + (0.5 * dt) ** 2))
        return res

    def gated(x, xv, cands):
        for y, yv in cands:
            if ((x - y) ** 2 / (xv + yv + 2 * C2.REG_VAR)).sum() < C2.CHI2_99 and np.linalg.norm(x - y) <= 4.0:
                return True
        return False

    def known_at(i, f2, j_excl_tid=None):
        """positions i will hold at frame f2 without new sends: own set + table + in-flight packets (decoded)."""
        pts = [e[0] for e in own(i, f2)]
        for (rcv, snd), tb in table.items():
            if rcv != i:
                continue
            for tid, (p, v, var, t0) in tb.items():
                if (snd, tid) == j_excl_tid:
                    continue
                dt = T[f2] - t0
                if dt <= C2.MEM_S:
                    pts.append(p + v * dt)
        for fa in range(0, f2 + 1):
            for (rcv, data, nb, snd, items) in inflight.get(fa, []):
                if rcv != i:
                    continue
                for it in items:
                    if it[0] == "upd" and (snd, it[1]) != j_excl_tid:
                        pts.append(it[2] + it[3] * (T[f2] - it[5]))
        return pts

    def rx_fused(i, f_now, f2, own_list):
        """v2 oracle: receiver i's FUSED set at frame f2 with the receiver's own processing (deletes, newest-timestamp
        rule, expiry, sender-by-sender association + CI), from the current tables plus every in-flight packet arriving
        by f2. No new sends from the current frame are included: this is the no-send continuation for every candidate
        update of the current frame (existing knowledge about the candidate track is kept)."""
        tabs = {snd: dict(tb) for (rcv, snd), tb in table.items() if rcv == i}
        for fa in range(f_now, f2 + 1):
            for (rcv, data, nb, snd, dec) in inflight.get(fa, []):
                if rcv != i:
                    continue
                tb = tabs.setdefault(snd, {})
                for it in dec:
                    if it[0] == "del":
                        tb.pop(it[1], None)
                    else:
                        _, tid, p, v, std, t_s = it
                        if tid in tb and tb[tid][3] > t_s:
                            continue
                        tb[tid] = (p, v, std ** 2, t_s)
        recv = []
        for snd, tb in tabs.items():
            for tid, (p, v, var, t0) in tb.items():
                dt = T[f2] - t0
                if dt > C2.MEM_S:
                    continue
                recv.append((p + v * dt, var + (1.5 ** 2) * dt ** 4 / 4 + (0.5 * dt) ** 2, snd))
        return [e[0] for e in C2.fuse_sets(own_list, recv, "assoc")]

    def own_noobs(i, f_now, f2):
        """receiver i's own estimates at f2 using only what it observed up to f_now (no future observations)."""
        res = []
        live_ids = set(S.live(i, f_now).keys())
        for tid, key in S.lastdet[i][f_now].items():
            m, P, hits = S.kfstate[key]
            if tid not in live_ids and hits < 2:
                continue
            dt = T[f2] - T[key[2]]
            if dt > C2.MEM_S:
                continue
            if dt == 0:
                res.append((m[:2].copy(), np.array([P[0, 0], P[1, 1]])))
            else:
                k = S.key_idx[key]
                res.append((m[:2] + C.interp(S.off[k], dt), 2 * C.interp(S.sc[k], dt) ** 2))
        return res

    for f in range(NF):
        order = np.random.default_rng((seed, f, 99)).permutation(5) if cfg["ro"] else range(5)
        for j in order:
            live = S.live(j, f)
            ids = [tid % (1 << C2.ID_BITS) for tid, sn in live.items() if sn["hits"] >= 2]
            if need_feat:
                ownP = np.array([sn_["m"][:2] for sn_ in live.values()]).reshape(-1, 2)
                rep_pos = {o_: np.array([r_[0] for r_ in reports_from(j, o_, f)]).reshape(-1, 2) for o_ in range(5) if o_ != j}
            out["id_collisions"] += len(ids) - len(set(ids))
            for i in range(5):
                if i == j:
                    continue
                st = sent[(j, i)]
                dels = []
                for tid in list(st):
                    if tid not in live:
                        dels.append(("del", tid))
                        del st[tid]
                # channel draw for this link/frame (same CRN stream as coverage2, chunk 0)
                rng = np.random.default_rng((seed, f, j, i, 0))
                lost = rng.random() < 0.0
                D = int(rng.integers(0, 3)) if cfg["delay"] == "rd" else int(cfg["delay"][1:])
                D_hat = 1 if cfg["delay"] == "rd" else D
                # causal arrival-time estimate: mean past frame interval (future irregular timestamps are not known)
                dt_hat = D_hat * ((T[f] - T[0]) / f if f > 0 else FRAME_S)
                kcache = {}

                def K(kind, d=D):
                    """v2 receiver knowledge (fused positions), computed once per (link, frame, kind, delay)."""
                    if (kind, d) not in kcache:
                        if kind == "now":
                            kcache[(kind, d)] = rx_fused(i, f, f, own(i, f))
                        elif kind == "fut_priv":
                            kcache[(kind, d)] = rx_fused(i, f, f + d, own(i, f + d))
                        else:                      # causal continuation: no future own observations
                            kcache[(kind, d)] = rx_fused(i, f, f + d, own_noobs(i, f, f + d))
                    return kcache[(kind, d)]
                rep = reports_from(j, i, f) if (q in ("Q2", "Q3", "Q4") or need_feat) else None
                if need_feat:
                    rep_age = np.array([T[f] - v_[3] for v_ in table[(j, i)].values() if T[f] - v_[3] <= C2.MEM_S])
                    do_log = log_frac > 0 and np.random.default_rng((seed, f, j, i, 7)).random() < log_frac
                    link_rows = []
                    # receiver footprint summary as broadcast by i at f - D_hat (centroid, covariance, count of its own set)
                    Pi = np.array([e_[0] for e_ in own(i, max(f - D_hat, 0))]).reshape(-1, 2)
                    if len(Pi) >= 2:
                        fp_c = Pi.mean(0)
                        fp_S = np.cov(Pi.T) + 4.0 * np.eye(2)
                        fp_Si = np.linalg.inv(fp_S)
                        fp_r = math.sqrt(float(np.trace(fp_S)))
                    else:
                        fp_c = None
                rec_now = [e[0] for e in last_est.get(i, [])] if q in ("Q7", "Q7g", "Q7p") else None
                known_fut = None
                cand = []
                for tid, sn in live.items():
                    if sn["hits"] < 2:
                        continue
                    msg = S.objt_msg(j, tid, f)
                    if msg is None:
                        continue
                    p, v, var = msg
                    std = np.sqrt(var)
                    pq = np.array([C2.dq_uniform(C2.q_uniform(x, C2.P_STEP, C2.P_BITS), C2.P_STEP, C2.P_BITS) for x in p])
                    vq = np.array([C2.dq_uniform(C2.q_uniform(x, C2.V_STEP, C2.V_BITS), C2.V_STEP, C2.V_BITS) for x in v])
                    prev = st.get(tid)
                    stale = (f - prev[3]) if prev else 1e6
                    gid = sn.get("gt", -1)

                    def tgt(fr, g_filter):
                        if gid < 0:
                            return None if g_filter else pq + vq * (T[fr] - T[f])
                        return gt_pos(S, fr, gid)
                    if q == "Q0":
                        s = stale
                    elif q == "Q0g":
                        s = stale if gid >= 0 else -1.0
                    elif q in ("Q1", "Q1g", "Q1r"):
                        s = 1e6 if prev is None else float(np.linalg.norm(prev[0] + prev[1] * (T[f] - prev[2]) - pq))
                        if q == "Q1g" and gid < 0:
                            s = 0.0
                        if q == "Q1r" and prev is not None and f - prev[3] >= cfg["refresh"]:
                            s = 1e6
                    elif q == "Q7p":
                        g0 = tgt(max(f - 1, 0), False)
                        s = 0.0 if (g0 is None or covers(rec_now, g0)) else 1.0
                        s += 1e-3 * min(stale, 100) if s > 0 else 0.0
                    elif q in ("Q7x", "Q7xg"):
                        g0 = tgt(f, q == "Q7xg")
                        s = 0.0 if (g0 is None or covers(K("now"), g0)) else 1.0
                        s += 1e-3 * min(stale, 100) if s > 0 else 0.0
                    elif q in ("Q8x", "Q8xg"):
                        g2 = tgt(f + D, q == "Q8xg") if f + D < NF else None
                        s = 0.0 if (g2 is None or covers(K("fut_priv"), g2)) else 1.0
                        s += 1e-3 * min(stale, 100) if s > 0 else 0.0
                    elif q == "Q8c":
                        ds = (0, 1, 2) if cfg["delay"] == "rd" else (D,)
                        lack = []
                        for d in ds:
                            if f + d >= NF:
                                lack.append(0.0)
                                continue
                            g2 = tgt(f + d, False)
                            lack.append(0.0 if (g2 is None or covers(K("fut_causal", d), g2)) else 1.0)
                        s = float(np.mean(lack))
                        s += 1e-3 * min(stale, 100) if s > 0 else 0.0
                    elif q == "Q2":
                        s = (0.0 if gated(pq, var, rep) else 1.0) + 1e-3 * min(stale, 100)
                    elif q == "Q3":
                        beliefs = list(rep)
                        if prev is not None:
                            dt = T[f] - prev[2]
                            beliefs.append((prev[0] + prev[1] * dt, prev[4] + (1.5 ** 2) * dt ** 4 / 4 + (0.5 * dt) ** 2))
                        if beliefs:
                            s = min(float(((pq - y) ** 2 / (var + yv + 2 * C2.REG_VAR)).sum()) for y, yv in beliefs)
                        else:
                            s = 1e6
                    elif q == "Q4":
                        cov_i = 1.0 if gated(pq, var, rep) else 0.0
                        if prev is None:
                            pf = 1.0
                        else:
                            dt = T[f] - prev[2] + dt_hat
                            delta = (pq + vq * dt_hat) - (prev[0] + prev[1] * dt)
                            sig2 = var + prev[4] + (1.5 ** 2) * dt ** 4 / 4 + (0.5 * dt) ** 2
                            # P(|N(delta, diag sig2)| > 2 m), approximated by an isotropic noncentral chi2 tail
                            s2 = float(np.mean(sig2))
                            lam = float((delta ** 2).sum() / s2)
                            pf = _ncx2_sf(4.0 / s2, lam)
                        s = (1 - cov_i) * pf
                    elif q in ("Q7", "Q7g"):
                        if gid < 0:
                            g0 = None if q == "Q7g" else pq          # knowledge-only oracle: a false track is judged by its own position
                        else:
                            g0 = gt_pos(S, max(f - 1, 0), gid)
                        if g0 is None:
                            s = 0.0
                        else:
                            s = 0.0 if covers(rec_now, g0) else 1.0
                        s += 1e-3 * min(stale, 100) if s > 0 else 0.0
                    elif q in ("Q8", "Q8g"):
                        f2 = f + D
                        if f2 >= NF:
                            g2 = None
                        elif gid < 0:
                            g2 = None if q == "Q8g" else pq + vq * (T[f2] - T[f])
                        else:
                            g2 = gt_pos(S, f2, gid)
                        if g2 is None:
                            s = 0.0
                        else:
                            s = 0.0 if covers(known_at(i, f2, (j, tid)), g2) else 1.0
                        s += 1e-3 * min(stale, 100) if s > 0 else 0.0
                    if need_feat:
                        beliefs = list(rep)
                        if prev is not None:
                            dtb = T[f] - prev[2]
                            beliefs.append((prev[0] + prev[1] * dtb, prev[4] + (1.5 ** 2) * dtb ** 4 / 4 + (0.5 * dtb) ** 2))
                        d2q3 = min(float(((pq - y) ** 2 / (var + yv + 2 * C2.REG_VAR)).sum()) for y, yv in beliefs) if beliefs else 1e6
                        h = sn["tr"].hist[:sn["nh"]]
                        lastdet = [e for e in h if e[3] == 1]
                        P_ = sn["P"]
                        if len(rep):
                            dr = np.linalg.norm(rep_pos[i] - pq, axis=1)
                            kmin = int(np.argmin(dr))
                            d_rep, a_rep = float(min(dr[kmin], 50.0)), float(rep_age[kmin]) if kmin < len(rep_age) else 5.0
                        else:
                            d_rep, a_rep = 50.0, 5.0
                        n_oth = sum(1 for o_, A_ in rep_pos.items() if o_ != i and len(A_) and np.min(np.linalg.norm(A_ - pq, axis=1)) < 4.0)
                        dn = np.linalg.norm(ownP - sn["m"][:2], axis=1) if len(ownP) else np.zeros(0)
                        x = np.array([sn["hits"], sn["nh"], sn["nh"] - 1 - max((k_ for k_, e in enumerate(h) if e[3] == 1), default=0),
                                      lastdet[-1][4] if lastdet else 0.0, math.log(float(np.mean(var)) + 1e-6),
                                      math.log(P_[0, 0] + P_[1, 1] + 1e-6), float(np.linalg.norm(vq)),
                                      float((dn < 10).sum() - 1), float((dn < 30).sum() - 1),
                                      float(prev is not None), float(min(stale, 20)),
                                      float(min(np.linalg.norm(prev[0] + prev[1] * (T[f] - prev[2]) - pq), 20.0)) if prev else 20.0,
                                      math.log1p(min(d2q3, 1e4)), float(gated(pq, var, rep)), d_rep, a_rep, float(len(rep)),
                                      float(min(T[f] - last_rx[(j, i)], 5.0)) if (j, i) in last_rx else 5.0,
                                      float(n_oth), float(1 if cfg["delay"] == "rd" else D), float(min(f, 5))], float)
                        if fp_c is not None:
                            dd_ = pq - fp_c
                            x = np.r_[x, min(math.sqrt(float(dd_ @ fp_Si @ dd_)), 20.0), min(float(np.linalg.norm(dd_)) / fp_r, 20.0),
                                      float(len(Pi))]
                        else:
                            x = np.r_[x, 20.0, 20.0, float(len(Pi))]
                        if q in LEARNED:
                            kind = cfg["model"]
                            if q == "Lq":
                                s = head_prob(kind, "q", x)
                            elif q == "Lqc":
                                s = head_prob(kind, "q", x) * head_prob(kind, "c", x)
                            elif q == "Lu":
                                s = head_prob(kind, "u", x)
                            elif q == "Lc0":
                                s = stale if head_prob(kind, "c", x) >= 0.5 else -1.0
                            elif q == "L3c":
                                s = d2q3 if head_prob(kind, "c", x) >= 0.5 else 0.0
                            elif q == "Lcf":                # counterfactual delivered-coverage gain minus false-track risk
                                s = head_prob(kind, "ucf", x) - head_prob(kind, "fpcf", x)
                        if do_log:
                            g_now = gt_pos(S, f, gid) if gid >= 0 else None
                            Yv = 1.0 if g_now is not None else 0.0
                            Kn = K("now")
                            Mv = (0.0 if covers(Kn, g_now) else 1.0) if g_now is not None else -1.0
                            Mp = 0.0 if covers(Kn, pq) else 1.0
                            # paired send/no-send label at realised arrival (privileged future, labels only): does delivering
                            # this message alone make the GT car covered at f+D (valid), or add an unmatched false track
                            if f + D < NF:
                                Kf = K("fut_priv")
                                m2 = pq + vq * (T[f + D] - T[f])
                                g2 = gt_pos(S, f + D, gid) if gid >= 0 else None
                                Ucf = 1.0 if (g2 is not None and not covers(Kf, g2) and np.linalg.norm(m2 - g2) <= 2.0) else 0.0
                                FPcf = 1.0 if (Yv == 0 and not covers(Kf, m2)) else 0.0
                            else:
                                Ucf = FPcf = -1.0
                            link_rows.append([seed, f, j, i, tid] + list(x[:21]) + [Yv, Mv, Mp, 0.0] + list(x[21:24]) + [Ucf, FPcf])
                    if s > cfg["thr"] or (q in ("Q0", "Q0g", "Lc0") and s >= 0):
                        cand.append((s, tid, p, v, std, pq, vq, var, gid))
                cand.sort(key=lambda x: -x[0])
                if cfg["cap"] != math.inf:
                    cand = cand[:cfg["cap"]]
                items = list(dels)
                for (s, tid, p, v, std, pq, vq, var, gid) in cand:
                    st[tid] = (pq, vq, T[f], f, var)
                    items.append(("upd", tid, p, v, std))
                out["n_upd"] += len(cand)
                if need_feat and do_log and link_rows:
                    sent_ids = {c_[1] for c_ in cand}
                    for r_ in link_rows:
                        r_[29] = 1.0 if r_[4] in sent_ids else 0.0
                    out["log"].extend(link_rows)
                if q in LEARNED and "fp" in cfg["model"]:
                    out["bits"] += FP_BITS          # footprint summary i -> j (charged even when j sends nothing)
                if not items:
                    continue
                for k in range(0, len(items), 255):
                    data, nb = C2.encode(j, int(round(T[f] * 1000)), items[k:k + 255])
                    out["bits"] += nb
                    out["n_pkts"] += 1
                    if lost:
                        continue
                    if f + D < NF:
                        snd, t_s, dec = C2.decode(data, nb, int(round(T[f] * 1000)))
                        dec = [it if it[0] == "del" else it + (t_s,) for it in dec]
                        inflight[f + D].append((i, data, nb, snd, dec))
        for (i, data, nb, snd, dec) in inflight.pop(f, []):
            tb = table[(i, snd)]
            last_rx[(i, snd)] = T[f]
            for it in dec:
                if it[0] == "del":
                    tb.pop(it[1], None)
                else:
                    _, tid, p, v, std, t_s = it
                    if tid in tb and tb[tid][3] > t_s:
                        continue
                    tb[tid] = (p, v, std ** 2, t_s)
        for i in range(5):
            recv = []
            for j in range(5):
                if j == i:
                    continue
                tb = table[(i, j)]
                for tid in list(tb):
                    p, v, var, t0 = tb[tid]
                    dt = T[f] - t0
                    if dt > C2.MEM_S:
                        del tb[tid]
                        continue
                    recv.append((p + v * dt, var + (1.5 ** 2) * dt ** 4 / 4 + (0.5 * dt) ** 2, j))
            est = C2.fuse_sets(own(i, f), recv, "assoc")
            last_est[i] = est
            out["frames"].append((i, f, est))
    return out


def _ncx2_sf(x, lam, n=400, seed=0):
    """P(X > x) for X ~ noncentral chi2 with 2 dof and noncentrality lam (series form)."""
    # Marcum-Q via Poisson mixture of central chi2_{2+2m}: sf = sum_m Pois(m; lam/2) * Q(1+m, x/2)
    if lam < 1e-9:
        return math.exp(-x / 2)
    tot, w = 0.0, math.exp(-lam / 2)
    for m in range(0, 200):
        # upper regularized gamma Q(m+1, x/2) for integer m+1: exp(-x/2) * sum_{r<=m} (x/2)^r / r!
        if m == 0:
            qg, term = math.exp(-x / 2), math.exp(-x / 2)
        else:
            term *= (x / 2) / m
            qg += term
        tot += w * qg
        w *= (lam / 2) / (m + 1)
        if w < 1e-12 and m > lam:
            break
    return min(max(tot, 0.0), 1.0)


_orig_run_arm = C2.run_arm


def run_arm_dispatch(S, arm, seed):
    if arm.startswith(("Q", "L")):
        return run_arm_q(S, arm, seed)
    return _orig_run_arm(S, arm, seed)


C2.run_arm = run_arm_dispatch

_orig_scene_job = C2.scene_job


def scene_job_oof(args):
    """ISWM_MODEL_MAP (objt_oof.py scene_map.json): per-scene out-of-fold OBJ-T model and its fold normalisation."""
    if os.environ.get("ISWM_MODEL_MAP"):
        import json
        smap = json.load(open(os.environ["ISWM_MODEL_MAP"]))["scene_map"]
        name = args[0]
        if name not in smap:
            raise KeyError(f"{name} not in ISWM_MODEL_MAP (out-of-fold model required)")
        base = os.path.dirname(os.path.abspath(os.environ["ISWM_MODEL_MAP"]))
        pt, nz = (os.path.join(base, x) for x in smap[name])     # paths relative to the map file
        z = np.load(nz)
        args = args[:6] + (pt, (z["mean"], z["std"])) + args[8:]
    return _orig_scene_job(args)


C2.scene_job = scene_job_oof

CAPS = ("N1", "N2", "N4", "N8", "Ninf")
QS = ("Q0", "Q1", "Q2", "Q3", "Q4", "Q7", "Q8", "Q7g", "Q8g")
DELAYS = ("d1", "d2", "rd")


def q_arms():
    """exploratory grid v1 (08/12; its Q7/Q8/Q7g/Q8g oracles are superseded by the v2 oracles)."""
    arms = ["O-OBJT", "S-OBJT-OBJT-full-d1", "S-OBJT-OBJT-et1-d1"]
    for d in DELAYS:
        for qq in QS:
            for c in CAPS:
                arms.append(f"{qq}-{d}-{c}")
    return arms


CAPS2 = ("N2", "N4", "N8", "Ninf")
CAP_FAMS2 = ("Q0", "Q0g", "Q2", "Q3", "Q4", "Q7p", "Q7x", "Q8c", "Q8x", "Q7xg", "Q8xg")
THR2 = ("t0.5", "t1", "t2", "t3", "t5")
DELAYS2 = ("d1", "rd")


def q2_arms():
    """grid v2: corrected oracles (fused receiver, no-send continuation), quality-only oracles, threshold sweeps."""
    arms = ["O-OBJT", "S-OBJT-OBJT-full-d1", "S-OBJT-OBJT-et1-d1"]
    for d in DELAYS2:
        for qq in CAP_FAMS2:
            for c in CAPS2:
                arms.append(f"{qq}-{d}-{c}")
        for qq in ("Q1", "Q1g"):
            for t in THR2:
                arms.append(f"{qq}-{d}-Ninf-{t}")
        for t in ("t1", "t2", "t3"):
            arms.append(f"Q1r-{d}-Ninf-{t}-r5")
    return arms


GRID = os.environ.get("ISWM_GRID", "v1")
C2.DEFAULT_ARMS = q2_arms if GRID == "v2" else q_arms


def family(arm):
    """(rule incl. model/order variant, delay): Lq-d1-N4 -> ("Lq", "d1"), Lq-d1-N4-mlr -> ("Lq-mlr", "d1").
    Fixed 09/12: variants were pooled into one family before (r0 Lq/Lqc curves mixed LR and MLP points)."""
    p = arm.split("-")
    return p[0] + "".join("-" + x for x in p[2:] if x == "ro" or x.startswith("m")), p[1]


RATES = tuple(float(x) for x in os.environ.get("ISWM_RATES", "1.5,3.0,6.0").split(","))
MATCHED = [("Q7x", "Q7p"), ("Q8c", "Q7x"), ("Q8x", "Q8c"), ("Q8x", "Q7x"), ("Q8xg", "Q8x"), ("Q8xg", "Q0g"),
           ("Q0g", "Q0"), ("Q7x", "Q4"), ("Q8c", "Q4"), ("Q4", "Q1"), ("Q4", "Q2"), ("Q4", "Q3"), ("Q4", "Q1r"),
           ("Q2", "Q1"), ("Q1g", "Q1"), ("Q8xg", "Q1g")]
if os.environ.get("ISWM_MATCHED"):                      # e.g. "Q7x:Q3,Q8c:Q3" for re-analysis with --load
    MATCHED = [tuple(x.split(":")) for x in os.environ["ISWM_MATCHED"].split(",")]


def _interp(xs, ys, r):
    o = np.argsort(xs)
    xs, ys = np.asarray(xs)[o], np.asarray(ys)[o]
    if r < xs[0] or r > xs[-1]:
        return np.nan
    return float(np.interp(r, xs, ys))


def post_hook(res, arms, order, boots, stat, summ):
    """Pareto curves per (family, delay) and matched-RATE contrasts: each family's metric (AP, F1, G3@p, G4@p) is
    interpolated linearly in actual kbit/s at RATES; differences between families get scene-bootstrap CIs (rates are
    taken from the full sample, metrics recomputed per resample). Same cap N is NOT the same rate."""
    fams = collections.defaultdict(list)
    for a in arms:
        if a.startswith(("Q", "L")) and a in summ:
            fams[family(a)].append(a)
    res["pareto"] = {}
    for (fq, d), al in fams.items():
        res["pareto"][f"{fq}-{d}"] = [dict(arm=a, kbit_s=summ[a]["kbit_per_rx_s"], AP=summ[a]["AP"], F1=summ[a]["F1"],
                                         precision=summ[a]["precision"], G3_at_p=summ[a]["recall_at_p_by_group"]["G3"],
                                         G4_at_p=summ[a]["recall_at_p_by_group"]["G4"], disc_1s=summ[a]["discovery_km"][2],
                                         reacq_1s=summ[a]["reacq_km"][2]) for a in al]
    if GRID != "v2":
        return
    nb = int(os.environ.get("ISWM_NBOOT", "200"))
    res["matched_rate"] = {}
    cache = {}

    def st(a, bi):
        if (a, bi) not in cache:
            idx = order if bi < 0 else [order[k] for k in boots[bi]]
            cache[(a, bi)] = stat(a, idx)
        return cache[(a, bi)]

    for d in DELAYS2:
        for fa, fb in MATCHED:
            A, B = fams.get((fa, d)), fams.get((fb, d))
            if not A or not B:
                continue
            xa = [summ[a]["kbit_per_rx_s"] for a in A]
            xb = [summ[b]["kbit_per_rx_s"] for b in B]
            for r in RATES:
                def diff(bi):
                    va = np.array([st(a, bi) for a in A])
                    vb = np.array([st(b, bi) for b in B])
                    return np.array([_interp(xa, va[:, m], r) - _interp(xb, vb[:, m], r) for m in range(4)])
                est = diff(-1)
                if np.all(np.isnan(est)):
                    continue
                bs = np.array([diff(bi) for bi in range(min(nb, len(boots)))])
                res["matched_rate"][f"{fa} - {fb} @ {d} {r} kbit/s"] = {
                    k: [float(est[m]), float(np.nanquantile(bs[:, m], .025)), float(np.nanquantile(bs[:, m], .975))]
                    for m, k in enumerate(("AP", "F1", "G3_at_p", "G4_at_p"))}
                print(f"{fa} - {fb} @ {d} {r}: AP {est[0]:+.4f} G4@p {est[3]:+.3f}", flush=True)
    # knowledge x reliability factorial at matched rate: I = J(QC) - J(Q) - J(C) + J(0), bootstrapped directly
    # ISWM_FACTORIAL="Q0,Q0g,Q7x,Q7xg;Q0,Lc0,Lq,Lqc" = (none, reliability only, knowledge only, both) per tuple
    res["factorial_rate"] = {}
    for tup in [t.split(",") for t in os.environ.get("ISWM_FACTORIAL", "").split(";") if t]:
        f0, fc, fq, fqc = tup
        for d in DELAYS2:
            F = [fams.get((x, d)) for x in (f0, fc, fq, fqc)]
            if not all(F):
                continue
            xs = [[summ[a]["kbit_per_rx_s"] for a in al] for al in F]
            for r in RATES:
                def terms(bi):
                    v = []
                    for al, x in zip(F, xs):
                        va = np.array([st(a, bi) for a in al])
                        v.append(np.array([_interp(x, va[:, m], r) for m in range(4)]))
                    j0, jc, jq, jqc = v
                    return np.stack([jc - j0, jq - j0, jqc - j0, jqc - jq - jc + j0])
                est = terms(-1)
                if np.all(np.isnan(est)):
                    continue
                bs = np.array([terms(bi) for bi in range(min(nb, len(boots)))])
                key = f"[{f0},{fc},{fq},{fqc}] @ {d} {r} kbit/s"
                res["factorial_rate"][key] = {
                    eff: {k: [float(est[e, m]), float(np.nanquantile(bs[:, e, m], .025)),
                              float(np.nanquantile(bs[:, e, m], .975))]
                          for m, k in enumerate(("AP", "F1", "G3_at_p", "G4_at_p"))}
                    for e, eff in enumerate(("C_only", "Q_only", "QC", "interaction"))}
                ii = res["factorial_rate"][key]["interaction"]["AP"]
                print(f"factorial {key}: I(AP) {ii[0]:+.4f} [{ii[1]:+.4f},{ii[2]:+.4f}]", flush=True)


C2.POST_HOOK = post_hook
if GRID == "v2":
    C2.EXTRA_CONTRASTS = [(f"{a}-{d}-{c}", f"{b}-{d}-{c}") for d in DELAYS2 for c in CAPS2
                          for a, b in (("Q7x", "Q7p"), ("Q8c", "Q7x"), ("Q8x", "Q8c"), ("Q8xg", "Q8x"), ("Q8xg", "Q0g"))]
else:
    C2.EXTRA_CONTRASTS = [(f"{a}-{d}-{c}", f"{b}-{d}-{c}") for d in DELAYS for c in CAPS
                          for a, b in (("Q4", "Q1"), ("Q4", "Q2"), ("Q7", "Q4"), ("Q8", "Q7"), ("Q8", "Q4"), ("Q8g", "Q8"))]

if __name__ == "__main__":
    C2.main()
