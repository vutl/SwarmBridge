"""A1-2 PRef step 0c simulator (ours; numpy; scripted). Design: a1-2-pref-design.md section 6 (pre-declared).

Same environment, channel and arms as pref2.py (step 0b). Additions:
- joint score S_joint = sum_{F,v} b(F, v) 1[v < c] (1 - e_F) (arms with joint=True); product score
  P(stale) x P(delivery) otherwise (= pref2);
- a window of the last D + 1 forward link states (F_{t-D}, ..., F_t) in the filter, so that delayed
  observations are conditioned exactly; bit 0 of the window index = newest state;
- forward-link observation settings L0 (none), L1 (noisy F_{t-1}), L2 (exact F_{t-1} every M slots),
  L3 (exact F_{t-d}), L4 (exact F_t, privileged);
- charged reports: effective send budget K - kappa * n_reports (fixed schedule, paid up front).
With obs L0 and joint=False the simulator reproduces pref2.simulate (tested).
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pref2 as P2  # noqa: E402
from pref import link_model  # noqa: E402

DIM, N, T = P2.DIM, P2.N, P2.T
R_IDX, K_IDX, P_A, P_K, ACT = P2.R_IDX, P2.K_IDX, P2.P_A, P2.P_K, P2.ACT
greedy, move_lik = P2.greedy, P2.move_lik


def make_data(seeds, h, regime="R5b4", eps=0.0):
    d = P2.make_data(seeds, h, regime, eps)
    d["u_obs"] = np.stack([np.random.default_rng([int(s), 23]).random((N, 2, T)) for s in np.asarray(seeds)])
    return d


def slice_data(d, sl):
    out = dict(d)
    for k in ("pos0", "sw", "gv", "nu", "na", "ok_ch", "bad_ch", "u_obs"):
        out[k] = d[k][sl]
    out["E"] = out["pos0"].shape[0]
    return out


# ------------------------------------------------------------------ observation settings
def obs_spec(obs):
    """obs: None / ("L0",) / ("L1", q) / ("L2", M) / ("L3", d) / ("L4",). Returns (kind, param)."""
    if obs is None:
        return ("L0", None)
    return (obs[0], obs[1] if len(obs) > 1 else None)


def obs_delay(obs):
    kind, prm = obs_spec(obs)
    return {"L0": 0, "L1": 1, "L2": 1, "L3": prm, "L4": 0}[kind]


def obs_slots(obs):
    """Slots t (decision times) at which a report about F_{t - d} is available (L1-L3)."""
    kind, prm = obs_spec(obs)
    if kind == "L1":
        return [t for t in range(1, T)]
    if kind == "L2":
        return [t for t in range(1, T) if t % prm == 0]
    if kind == "L3":
        return [t for t in range(prm, T)]
    return []


def n_reports(obs):
    return 2 * len(obs_slots(obs))


def window_model(regime, D):
    e_l, TM, pi = link_model(regime)
    S = 2 ** (D + 1)
    s = np.arange(S)
    TW = np.zeros((S, S))
    for a in range(S):
        for f in range(2):
            b = ((a << 1) & (S - 1)) | f
            TW[a, b] += TM[a & 1, f]
    init = pi.copy()
    for _ in range(D):
        nxt = np.zeros(2 * len(init))
        for a in range(len(init)):
            for f in range(2):
                nxt[(a << 1) | f] += init[a] * TM[a & 1, f]
        init = nxt
    dS = 1 - e_l[s & 1]
    return S, TW, init, dS


FILTER = ("RF", "RFB", "REFK", "REFKL")
ROUND = True        # round scores to 1e-12 (deterministic ties); False reproduces pref2 bit for bit


def simulate(data, arm, param=None, K=4, joint=False, obs=None, kappa=0.0, record=False, record_sends=False):
    """arm in nocomm, REFC, PER, EoC, EoCR, REFU, RF, RFB, REFK, REFKL. joint: S_joint score (filter arms).
    obs: observation setting (filter arms only). kappa: report cost in sends (charged variant)."""
    E, V, eps = data["E"], data["V"], data["eps"]
    gv, sw, okc, badc = data["gv"], data["sw"], data["ok_ch"], data["bad_ch"]
    ei = np.arange(E)[:, None, None]
    ai = np.arange(N)[None, :, None]
    pos = data["pos0"].copy()
    hv = np.zeros((E, N, 2), np.int64)
    c = np.zeros((E, N, 2), np.int64)
    kind, oprm = obs_spec(obs)
    filt = arm in FILTER
    assert filt or kind == "L0"
    budget = float(K) - (kappa * n_reports(obs) if kind in ("L1", "L2", "L3") else 0.0)
    left = np.full((E, N), 1e6 if arm == "REFU" else budget)
    rew = np.zeros((E, T))
    sends = np.zeros((E, N), np.int64)
    receipts = np.zeros((E, N, 2), np.int64)
    stale = np.zeros(E)
    acked = np.zeros((E, N, 2), np.int64)
    last_t = np.full((E, N, 2), -10 ** 6)
    last_v = np.zeros((E, N, 2), np.int64)
    sent_prev = np.zeros((E, N, 2), bool)
    c_prev = np.zeros((E, N, 2), np.int64)
    rec_arr = np.zeros((E, N, 2), bool)
    rec_val = np.zeros((E, N, 2), np.int64)
    last_rec = np.full((E, N, 2), -10 ** 6)
    prev_pos = pos.copy()
    vr = np.arange(V)
    oslots = set(obs_slots(obs))
    if filt:
        e_l, _, _ = link_model(data["regime"])
        D = max(obs_delay(obs) - 1, 0)
        S, TW, init, dS = window_model(data["regime"], D)
        TM = link_model(data["regime"])[1]
        bit0 = (np.arange(S) & 1)
        W = DIM if arm == "RFB" else 1
        b = np.zeros((E, N, 2, S, V, W))
        b[..., 0, :] = init[:, None] / W
        h = data["h"]
        WT = (1 - h) * np.eye(W) + (h / (W - 1)) * (1 - np.eye(W)) if W > 1 else np.eye(1)
    rec = dict(p_stale=[], true_stale=[], true_v_mass=[], p_bad=[], true_bad=[], p_del=[], ok=[], tsr=[]) \
        if record else None
    send_log = np.zeros((E, N, 2, T), bool) if record_sends else None
    for t in range(T):
        if t >= 1:
            c = c + sw[:, :, :, t]
        c_ch = c[:, R_IDX, K_IDX]
        hv_ch = hv[:, R_IDX, K_IDX]
        last_rec = np.where(rec_arr, t, last_rec)
        # ---------------- sender information state
        if filt and t >= 1:
            b = b * np.where(rec_arr[..., None], vr == rec_val[..., None], True)[:, :, :, None, :, None]
            if arm == "RFB":
                pr = prev_pos[:, R_IDX]
                nw = pos[:, R_IDX]
                gvr = gv[:, R_IDX, K_IDX]
                b = b * move_lik(pr, nw, gvr, K_IDX, eps)[:, :, :, None, :, :]
            b = b / b.sum((3, 4, 5), keepdims=True)
            d = dS[None, None, None, :, None, None]
            lt = ((vr < c_prev[..., None]) & sent_prev[..., None])[:, :, :, None, :, None]
            moved = (b * lt).sum(4) * d[..., 0, :]                                   # (E, 3, 2, S, W)
            b = b - b * lt * d
            onehot = (vr == c_prev[..., None])[:, :, :, None, :, None]
            b = b + np.where(sent_prev[..., None, None, None], moved[:, :, :, :, None, :] * onehot, 0.0)
            if t in oslots:                                     # report about F_{t-dly}: window bit dly - 1
                dly = obs_delay(obs)
                y = badc[:, :, :, t - dly].astype(np.int64)
                if kind == "L1":
                    y = y ^ (data["u_obs"][:, :, :, t - 1] < oprm)      # noise of the slot measured
                    q = oprm
                else:
                    q = 0.0
                bit = (np.arange(S) >> (dly - 1)) & 1
                lik = np.where(bit[None, None, None, :] == y[..., None], 1 - q, q)
                b = b * lik[..., None, None]
                b = b / b.sum((3, 4, 5), keepdims=True)
            if S == 2:
                b = np.einsum("eakfvw,fg->eakgvw", b, TW)
            else:                                               # shift window: drop oldest bit, append F_{t}
                m = b.reshape(E, N, 2, 2, S // 4, 2, V, W).sum(3)          # (.., higher, newest, V, W)
                b = (m[:, :, :, :, :, None] * TM[None, None, None, None, :, :, None, None]).reshape(E, N, 2, S, V, W)
            if W > 1:
                b = np.einsum("eakfvw,wx->eakfvx", b, WT)
        if filt and (kind == "L4" or arm == "REFKL"):
            Ft = badc[:, :, :, t].astype(np.int64)
            b = b * (bit0 == Ft[..., None])[..., None, None]
            b = b / b.sum((3, 4, 5), keepdims=True)
        if filt and arm in ("REFK", "REFKL"):
            b = b * (vr == hv_ch[..., None])[:, :, :, None, :, None]
            b = b / b.sum((3, 4, 5), keepdims=True)
        # ---------------- decision
        if filt:
            bv = b.sum(5)                                         # (E, 3, 2, S, V)
            stl = (vr < c_ch[..., None])[:, :, :, None, :]
            pf = bv.sum(4)                                        # (E, 3, 2, S)
            p_st = (bv * stl).sum((3, 4))
            p_del = (pf * dS).sum(3)
            score = (bv * stl * dS[:, None]).sum((3, 4)) if joint else p_st * p_del
            if ROUND:
                score = np.round(score, 12)                       # exact ties between facts -> k = 0
            elig = score >= param
            pri = np.where(elig, score, -1.0)
            if record:
                rec["p_stale"].append(p_st.copy())
                rec["true_stale"].append(hv_ch < c_ch)
                rec["true_v_mass"].append(np.take_along_axis(bv.sum(3), hv_ch[..., None], -1)[..., 0])
                rec["p_bad"].append((pf * bit0).sum(3))
                rec["true_bad"].append(badc[:, :, :, t].copy())
                rec["p_del"].append(p_del.copy())
                rec["ok"].append(okc[:, :, :, t].copy())
                rec["tsr"].append(t - last_rec)
        elif arm in ("nocomm", "REFC"):
            elig = np.zeros((E, N, 2), bool)
            pri = np.zeros((E, N, 2))
        elif arm == "PER":
            elig = np.full((E, N, 2), t >= 1 and t % param == 0)
            pri = -last_t + np.array([0.5, 0.0])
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
        kbest = np.argmax(pri, -1)
        do = elig.any(-1) & (left >= 1 - 1e-9)
        send = np.zeros((E, N, 2), bool)
        send[np.arange(E)[:, None], np.arange(N)[None, :], kbest] = do
        left -= do
        sends += do
        if record_sends:
            send_log[..., t] = send
        last_t = np.where(send, t, last_t)
        last_v = np.where(send, c_ch, last_v)
        # ---------------- receivers move, reward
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
        rec_val = hv_ch
        receipts += rec_arr
        acked = np.where(rec_arr, np.maximum(acked, rec_val), acked)
        newv = np.where(deliv, c_ch, -1)
        upd = np.full((E, N, 2), -1)
        for a in range(N):
            for k in range(2):
                upd[:, R_IDX[a, k], k] = newv[:, a, k]
        hv = np.maximum(hv, upd)
        sent_prev, c_prev = send, c_ch.copy()
    out = dict(J=rew.mean(1), sends=sends.mean(1), stale=stale / T, receipts=receipts.mean((1, 2)))
    if record:
        out["rec"] = {k2: np.array(x) for k2, x in rec.items()}       # (T, E, 3, 2)
    if record_sends:
        out["send_log"] = send_log
    return out


def run_chunked(data, arm, param, K, chunk=1000, **kw):
    """simulate over episode chunks (memory); concatenates per-episode outputs."""
    E = data["E"]
    outs = [simulate(slice_data(data, slice(i, i + chunk)), arm, param, K, **kw) for i in range(0, E, chunk)]
    res = {k: np.concatenate([o[k] for o in outs]) for k in ("J", "sends", "stale", "receipts")}
    if kw.get("record"):
        res["rec"] = {k: np.concatenate([o["rec"][k] for o in outs], axis=1) for k in outs[0]["rec"]}
    return res


THETAS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
SETTINGS = [("L0",), ("L1", 0.1), ("L1", 0.2), ("L1", 0.3), ("L2", 2), ("L2", 4), ("L2", 8),
            ("L3", 1), ("L3", 2), ("L3", 4), ("L4",)]
KAPPA = 1.0 / 16


def setting_name(s):
    return s[0] if len(s) == 1 else f"{s[0]}_{s[1]}"
