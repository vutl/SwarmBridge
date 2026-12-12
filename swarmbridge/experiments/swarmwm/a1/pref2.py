"""A1-2 PRef step 0b: sparse piggybacked receipts + two competing facts per sender (ours; numpy; scripted).

Design: reports/phases/2026-12-07_swarmwm/a1-2-pref-design.md section 4 (pre-declared before this code).

- 7x7 grid, N = 3, T = 40. Agent i's goal = (x_i, y_i); each component switches independently with hazard h to a
  uniform different value. x_i is observed only by agent i + 1, y_i only by agent i - 1.
- Channel (a, k): agent a sends component k of receiver R[a, k] (k = 0: x of a - 1; k = 1: y of a + 1).
  One budget K per sender, at most one packet per step (SKIP, k = 0 or k = 1).
- Every packet a -> r carries a piggybacked receipt: a's held version of the component r sends to a. So the receipt
  for channel (a, k) arrives only on r's own packets on its channel (r, 1 - k).
- Receiver: greedy toward (held x, held y), x first if |dx| >= |dy|; with prob eps a uniform random action of 5
  (clipped). Lag 1. Reward = mean_i 1[on current goal after the move]; J = mean over T.
Sender information state per fact: exact forward filter over (forward GE state F, receiver's held version v);
missing receipts treated as uninformative (declared approximation); RF+B adds the move likelihood and also tracks
the receiver's believed other component w (7 values, hazard-h switching); REF-K conditions on the true v; REF-KL also on the true F.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from channel import REGIMES, draw_trace  # noqa: E402
from pref import link_model  # noqa: E402

DIM, N, T = 7, 3, 40
R_IDX = np.array([[(a - 1) % N, (a + 1) % N] for a in range(N)])       # receiver of channel (a, k)
K_IDX = np.array([[0, 1]] * N)                                         # component carried by channel (a, k)
P_A, P_K = R_IDX, 1 - K_IDX                                            # partner channel carrying the receipt
ACT = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])
assert all(R_IDX[P_A[a, k], P_K[a, k]] == a for a in range(N) for k in range(2))


def make_data(seeds, h, regime="R5b4", eps=0.0):
    seeds = np.asarray(seeds, np.int64)
    E = len(seeds)
    pos0 = np.zeros((E, N, 2), np.int64)
    sw = np.zeros((E, N, 2, T), bool)
    vals = []
    nu = np.zeros((E, N, T))
    na = np.zeros((E, N, T), np.int64)
    ok_ch = np.zeros((E, N, 2, T), bool)
    bad_ch = np.zeros((E, N, 2, T), bool)
    reg = REGIMES[regime]
    for e, s in enumerate(seeds):
        g = np.random.default_rng([int(s), 21])
        pos0[e] = g.integers(0, DIM, (N, 2))
        v0 = g.integers(0, DIM, (N, 2))
        u = g.random((N, 2, T))
        cand = g.integers(0, DIM - 1, (N, 2, T))
        nu[e] = g.random((N, T))
        na[e] = g.integers(0, 5, (N, T))
        sw[e] = u < h
        sw[e, :, :, 0] = False
        ve = []
        for r in range(N):
            vr = []
            for k in range(2):
                lst = [int(v0[r, k])]
                for t in np.nonzero(sw[e, r, k])[0]:
                    cc = int(cand[r, k, t])
                    lst.append(cc + (cc >= lst[-1]))
                vr.append(lst)
            ve.append(vr)
        vals.append(ve)
        ok, bad = draw_trace(reg, int(s), T, N)
        for a in range(N):
            for k in range(2):
                ok_ch[e, a, k] = ok[:, a, R_IDX[a, k]]
                bad_ch[e, a, k] = bad[:, a, R_IDX[a, k]]
    V = max(len(l) for ve in vals for vr in ve for l in vr)
    gv = np.zeros((E, N, 2, V), np.int64)
    for e in range(E):
        for r in range(N):
            for k in range(2):
                l = vals[e][r][k]
                gv[e, r, k, :len(l)] = l
                gv[e, r, k, len(l):] = l[-1]
    return dict(E=E, V=V, pos0=pos0, sw=sw, gv=gv, nu=nu, na=na, ok_ch=ok_ch, bad_ch=bad_ch, regime=regime,
                h=h, eps=eps)


def greedy(pos, goal):
    d = goal - pos
    ax, ay = np.abs(d[..., 0]), np.abs(d[..., 1])
    mx = (ax >= ay) & (ax > 0)
    my = ~mx & (ay > 0)
    nxt = pos.copy()
    nxt[..., 0] += np.where(mx, np.sign(d[..., 0]), 0)
    nxt[..., 1] += np.where(my, np.sign(d[..., 1]), 0)
    return nxt


def move_lik(prev, new, gv_r, k, eps):
    """P(observed move | candidate value u of component k, receiver's believed other component w), shape
    (E, 3, 2, V, 7). prev/new (E, 3, 2, 2) receiver positions per channel, gv_r (E, 3, 2, V) candidate values."""
    E, _, _, V = gv_r.shape
    w = np.arange(DIM)
    u = gv_r[..., None]                                                   # (E, 3, 2, V, 1)
    ww = np.broadcast_to(w, u.shape[:-1] + (DIM,))
    uu = np.broadcast_to(u, ww.shape)
    kk = np.broadcast_to(k[None, :, :, None, None], ww.shape)
    tgt = np.stack([np.where(kk == 0, uu, ww), np.where(kk == 0, ww, uu)], -1)        # (E, 3, 2, V, 7, 2)
    p = np.broadcast_to(prev[:, :, :, None, None, :], tgt.shape)
    match = (greedy(p, tgt) == new[:, :, :, None, None, :]).all(-1).astype(float)      # (E, 3, 2, V, 7)
    if eps > 0:
        cand = np.clip(prev[..., None, :] + ACT, 0, DIM - 1)                              # (E, 3, 2, 5, 2)
        nact = (cand == new[..., None, :]).all(-1).sum(-1) / 5.0                           # (E, 3, 2)
        return (1 - eps) * match + eps * nact[..., None, None]
    return match


FILTER_ARMS = ("RF", "RFL", "RFB", "REFK", "REFKL")


def simulate(data, arm, param=None, K=4, record=False):
    E, V, eps = data["E"], data["V"], data["eps"]
    gv, sw, okc, badc = data["gv"], data["sw"], data["ok_ch"], data["bad_ch"]
    ei = np.arange(E)[:, None, None]
    ai = np.arange(N)[None, :, None]
    pos = data["pos0"].copy()
    hv = np.zeros((E, N, 2), np.int64)                       # receiver r's held version of its component k
    c = np.zeros((E, N, 2), np.int64)
    left = np.full((E, N), 10 ** 6 if arm == "REFU" else K)
    rew = np.zeros((E, T))
    sends = np.zeros((E, N), np.int64)
    receipts = np.zeros((E, N, 2), np.int64)
    stale = np.zeros(E)
    acked = np.zeros((E, N, 2), np.int64)
    last_t = np.full((E, N, 2), -10 ** 6)
    last_v = np.zeros((E, N, 2), np.int64)          # initial versions are known to the receivers
    sent_prev = np.zeros((E, N, 2), bool)
    c_prev = np.zeros((E, N, 2), np.int64)
    rec_arr = np.zeros((E, N, 2), bool)
    rec_val = np.zeros((E, N, 2), np.int64)
    prev_pos = pos.copy()
    filt = arm in FILTER_ARMS
    vr = np.arange(V)
    if filt:
        e_l, TM, pi = link_model(data["regime"])
        # belief over (F, v, w); w = receiver's believed other component (RF+B only; size 1 otherwise),
        # Markov with hazard h to a uniform different value (sender's model)
        W = DIM if arm == "RFB" else 1
        b = np.zeros((E, N, 2, 2, V, W))
        b[..., 0, :] = pi[:, None] / W
        h = data["h"]
        WT = (1 - h) * np.eye(W) + (h / (W - 1)) * (1 - np.eye(W)) if W > 1 else np.eye(1)
    rec = dict(p_stale=[], true_stale=[], true_v_mass=[]) if record else None
    for t in range(T):
        if t >= 1:
            c = c + sw[:, :, :, t]
        c_ch = c[:, R_IDX, K_IDX]                              # (E, 3, 2) current version per channel
        hv_ch = hv[:, R_IDX, K_IDX]
        # ---------------- sender information state
        if filt and t >= 1:
            b = b * np.where(rec_arr[..., None], vr == rec_val[..., None], True)[:, :, :, None, :, None]
            if arm == "RFB":
                pr = prev_pos[:, R_IDX]                         # (E, 3, 2, 2)
                nw = pos[:, R_IDX]
                gvr = gv[:, R_IDX, K_IDX]                       # (E, 3, 2, V)
                b = b * move_lik(pr, nw, gvr, K_IDX, eps)[:, :, :, None, :, :]
            b = b / b.sum((3, 4, 5), keepdims=True)
            d = (1 - e_l)[None, None, None, :, None, None]
            lt = ((vr < c_prev[..., None]) & sent_prev[..., None])[:, :, :, None, :, None]   # (E, 3, 2, 1, V, 1)
            moved = (b * lt).sum(4) * d[..., 0, :]                                          # (E, 3, 2, 2, W)
            b = b - b * lt * d
            onehot = (vr == c_prev[..., None])[:, :, :, None, :, None]
            b = b + np.where(sent_prev[..., None, None, None], moved[:, :, :, :, None, :] * onehot, 0.0)
            b = np.einsum("eakfvw,fg->eakgvw", b, TM)
            if W > 1:
                b = np.einsum("eakfvw,wx->eakfvx", b, WT)
        if filt and arm in ("REFK", "REFKL"):
            b = b * (vr == hv_ch[..., None])[:, :, :, None, :, None]
            if arm == "REFKL":
                Ft = badc[:, :, :, t].astype(np.int64)
                b = b * (np.arange(2) == Ft[..., None])[..., None, None]
            b = b / b.sum((3, 4, 5), keepdims=True)
        # ---------------- decision: one fact (or SKIP) per sender
        if filt:
            bv = b.sum(5)                                         # (E, 3, 2, F, V)
            p_st = (bv * (vr < c_ch[..., None])[:, :, :, None, :]).sum((3, 4))
            p_del = (bv.sum(4) * (1 - e_l)).sum(3)
            score = p_st * p_del
            if arm == "RFL":
                elig = (p_st >= param[0]) & (p_del >= param[1])
            else:
                elig = score >= param
            pri = np.where(elig, score, -1.0)
            if record:
                rec["p_stale"].append(p_st.copy())
                rec["true_stale"].append(hv_ch < c_ch)
                rec["true_v_mass"].append(np.take_along_axis(bv.sum(3), hv_ch[..., None], -1)[..., 0])
        elif arm in ("nocomm", "REFC"):
            elig = np.zeros((E, N, 2), bool)
            pri = np.zeros((E, N, 2))
        elif arm == "PER":
            elig = np.full((E, N, 2), t >= 1 and t % param == 0)
            pri = -last_t + np.array([0.5, 0.0])                # older last send first; ties -> k = 0
        elif arm == "EoC":
            elig = last_v < c_ch
            pri = np.broadcast_to(np.array([1.0, 0.0]), (E, N, 2)).copy()
        elif arm == "EoCR":
            elig = (acked < c_ch) & ((last_v < c_ch) | (t - last_t >= param))
            pri = -last_t + np.array([0.5, 0.0])
        elif arm == "REFU":
            elig = np.zeros((E, N, 2), bool)
            elig[:, :, t % 2] = True
            pri = np.zeros((E, N, 2))
        else:
            raise ValueError(arm)
        pri = np.where(elig, pri, -np.inf)
        kbest = np.argmax(pri, -1)                               # (E, 3)
        do = elig.any(-1) & (left > 0)
        send = np.zeros((E, N, 2), bool)
        send[np.arange(E)[:, None], np.arange(N)[None, :], kbest] = do
        left -= do
        sends += do
        last_t = np.where(send, t, last_t)
        last_v = np.where(send, c_ch, last_v)
        # ---------------- receivers move (held versions), reward
        hb = c if arm == "REFC" else hv
        tgt = np.stack([gv[ei[..., 0], ai[..., 0], 0, hb[..., 0]], gv[ei[..., 0], ai[..., 0], 1, hb[..., 1]]], -1)
        cur = np.stack([gv[ei[..., 0], ai[..., 0], 0, c[..., 0]], gv[ei[..., 0], ai[..., 0], 1, c[..., 1]]], -1)
        prev_pos = pos
        nxt = greedy(pos, tgt)
        if eps > 0:
            rnd = np.clip(pos + ACT[data["na"][:, :, t]], 0, DIM - 1)
            nxt = np.where((data["nu"][:, :, t] < eps)[..., None], rnd, nxt)
        pos = nxt
        rew[:, t] = (pos == cur).all(-1).mean(1)
        stale += (hb < c).any(-1).mean(1)
        # ---------------- deliveries and piggybacked receipts (arrive at t + 1)
        okt = okc[:, :, :, t]
        deliv = send & okt
        rec_arr = deliv[:, P_A, P_K]
        rec_val = hv_ch                                          # receiver's held version at the start of t
        receipts += rec_arr
        acked = np.where(rec_arr, np.maximum(acked, rec_val), acked)
        newv = np.where(deliv, c_ch, -1)                         # per channel -> per (receiver, component)
        upd = np.full((E, N, 2), -1)
        for a in range(N):
            for k in range(2):
                upd[:, R_IDX[a, k], k] = newv[:, a, k]
        hv = np.maximum(hv, upd)
        sent_prev, c_prev = send, c_ch.copy()
    out = dict(J=rew.mean(1), sends=sends.mean(1), stale=stale / T, receipts=receipts.mean((1, 2)))
    if record:
        out["rec"] = {k2: np.array(x) for k2, x in rec.items()}
    return out


GRIDS = {"PER": [1, 2, 3, 4, 5, 6, 8, 10, 13, 20], "EoCR": [1, 2, 3, 4, 6, 8, 10, 15],
         "RF": [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9],
         "RFL": [(s, l) for s in (0.1, 0.3, 0.5, 0.7, 0.9) for l in (0.2, 0.5, 0.8)]}
GRIDS["RFB"] = GRIDS["REFK"] = GRIDS["REFKL"] = GRIDS["RF"]
CAUSAL = ["PER", "EoC", "EoCR", "RF", "RFL"]
ALL_ARMS = ["nocomm", "PER", "EoC", "EoCR", "RF", "RFL", "RFB", "REFK", "REFKL", "REFU", "REFC"]
