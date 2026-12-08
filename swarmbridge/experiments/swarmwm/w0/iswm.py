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
DEF_THR = {"Q0": 0.0, "Q1": 1.0, "Q2": 0.5, "Q3": C2.CHI2_99, "Q4": 0.5, "Q7": 0.5, "Q8": 0.5, "Q7g": 0.5, "Q8g": 0.5}
FRAME_S = 0.42

# keep the GT per frame on the scene object (Q7/Q8 only)
_orig_init = C.Scene.__init__


def _init(self, name, T, dets, gt_f, *a, **k):
    _orig_init(self, name, T, dets, gt_f, *a, **k)
    self.gt_f = gt_f


C.Scene.__init__ = _init


def parse_q(arm):
    p = arm.split("-")
    cfg = dict(q=p[0], delay=p[1], cap=math.inf, thr=DEF_THR[p[0]])
    for x in p[2:]:
        if x.startswith("N"):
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

    for f in range(NF):
        for j in range(5):
            live = S.live(j, f)
            ids = [tid % (1 << C2.ID_BITS) for tid, sn in live.items() if sn["hits"] >= 2]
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
                fa = min(f + D_hat, NF - 1)
                dt_hat = T[fa] - T[f] if f + D_hat < NF else FRAME_S * D_hat
                rep = reports_from(j, i, f) if q in ("Q2", "Q3", "Q4") else None
                rec_now = [e[0] for e in last_est.get(i, [])] if q in ("Q7", "Q7g") else None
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
                    if q == "Q0":
                        s = stale
                    elif q == "Q1":
                        s = 1e6 if prev is None else float(np.linalg.norm(prev[0] + prev[1] * (T[f] - prev[2]) - pq))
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
                    if s > cfg["thr"] or (q == "Q0" and s >= 0):
                        cand.append((s, tid, p, v, std, pq, vq, var, gid))
                cand.sort(key=lambda x: -x[0])
                if cfg["cap"] != math.inf:
                    cand = cand[:cfg["cap"]]
                items = list(dels)
                for (s, tid, p, v, std, pq, vq, var, gid) in cand:
                    st[tid] = (pq, vq, T[f], f, var)
                    items.append(("upd", tid, p, v, std))
                out["n_upd"] += len(cand)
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
    if arm.startswith("Q"):
        return run_arm_q(S, arm, seed)
    return _orig_run_arm(S, arm, seed)


C2.run_arm = run_arm_dispatch

CAPS = ("N1", "N2", "N4", "N8", "Ninf")
QS = ("Q0", "Q1", "Q2", "Q3", "Q4", "Q7", "Q8", "Q7g", "Q8g")
DELAYS = ("d1", "d2", "rd")


def q_arms():
    arms = ["O-OBJT", "S-OBJT-OBJT-full-d1", "S-OBJT-OBJT-et1-d1"]
    for d in DELAYS:
        for qq in QS:
            for c in CAPS:
                arms.append(f"{qq}-{d}-{c}")
    return arms


C2.DEFAULT_ARMS = q_arms


def post_hook(res, arms, order, boots, stat, summ):
    """matched-bit comparison: for each (delay, arm family), the Pareto curve (kbit/s -> AP, G3/G4 at p) and values
    interpolated at common rates; family-vs-family differences at matched rates with scene-bootstrap CIs is left to
    the analysis script (needs per-scene stats); here we store the curves."""
    res["pareto"] = {}
    for d in DELAYS:
        for qq in QS:
            pts = []
            for c in CAPS:
                a = f"{qq}-{d}-{c}"
                if a in summ:
                    s = summ[a]
                    pts.append(dict(cap=c, kbit_s=s["kbit_per_rx_s"], AP=s["AP"], F1=s["F1"], maxF1=s["maxF1"],
                                    G3_at_p=s["recall_at_p_by_group"]["G3"], G4_at_p=s["recall_at_p_by_group"]["G4"],
                                    disc_1s=s["discovery_km"][2], reacq_1s=s["reacq_km"][2]))
            if pts:
                res["pareto"][f"{qq}-{d}"] = pts


C2.POST_HOOK = post_hook
C2.EXTRA_CONTRASTS = [(f"{a}-{d}-{c}", f"{b}-{d}-{c}") for d in DELAYS for c in CAPS
                      for a, b in (("Q4", "Q1"), ("Q4", "Q2"), ("Q7", "Q4"), ("Q8", "Q7"), ("Q8", "Q4"), ("Q8g", "Q8"))]

if __name__ == "__main__":
    C2.main()
