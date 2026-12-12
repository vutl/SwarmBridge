"""A1-2 PRef step 0: perishable private reference with lossy links (ours; numpy; scripted agents, no learning).

Design: reports/phases/2026-12-07_swarmwm/a1-2-pref-design.md (section 2, pre-declared before this code).

- 7x7 grid, N = 3, T = 40. Agent i's goal g_i is observed only by its sender s(i) = (i + 1) % 3.
  Goals switch with hazard h (t >= 1) to a uniform different cell; the version increases by 1.
  At t = 0 every receiver knows its goal (version 0). Positions visible to all (lag 0); no collisions.
- Scripted receiver: greedy move toward goal[held version] (x first if |dx| >= |dy|).
- Forward link s -> i: fact packet (current version) delivered for use from t + 1 if ok[t, s, i] (A1 channel).
  Reverse link i -> s: an ACK of the held version every step, at the sender from t + 1 if ok[t, i, s].
- Budget K fact packets per sender per episode.
- Team reward per step = mean_i 1[pos_i after the move == current goal_i]; J = mean over T steps.

Sender information state (the receiver-knowledge estimate, as in the A-P ISWM line): exact forward filter over
(forward GE state F, reverse GE state R, receiver's held version v), with the in-flight belief of own sends and the
ACKs; RF+B adds the likelihood of the receiver's observed move; REF-K conditions on the true v; REF-KL also on F.

Every sender-receiver pair is independent in step 0, so all episodes x 3 pairs are simulated as M rows.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from channel import REGIMES, draw_trace  # noqa: E402

DIM, N, T = 7, 3, 40
EPS_MOVE = 1e-9


# ----------------------------------------------------------------------------- episode data (CRN)
def make_data(seeds, h, regime="R5b4"):
    """Pre-drawn episode data, flattened to M = E * 3 sender-receiver pairs (row = e * 3 + i, receiver i)."""
    seeds = np.asarray(seeds, np.int64)
    E = len(seeds)
    pos0 = np.zeros((E, N, 2), np.int64)
    sw = np.zeros((E, N, T), bool)
    goals = []                                  # per (e, i): list of goal cells per version
    fwd_ok = np.zeros((E, N, T), bool)
    rev_ok = np.zeros((E, N, T), bool)
    fwd_bad = np.zeros((E, N, T), bool)
    reg = REGIMES[regime]
    for k, s in enumerate(seeds):
        g = np.random.default_rng([int(s), 11])
        pos0[k] = g.integers(0, DIM, (N, 2))
        g0 = g.integers(0, DIM * DIM, N)
        u = g.random((N, T))                    # switch uniforms: shared across h (CRN)
        cand = g.integers(0, DIM * DIM - 1, (N, T))
        sw[k] = u < h
        sw[k, :, 0] = False
        for i in range(N):
            cells = [int(g0[i])]
            for t in np.nonzero(sw[k, i])[0]:
                c = int(cand[i, t])
                cells.append(c + (c >= cells[-1]))   # uniform over cells != current
            goals.append(cells)
        ok, bad = draw_trace(reg, int(s), T, N)
        for i in range(N):
            sdr = (i + 1) % N
            fwd_ok[k, i] = ok[:, sdr, i]
            rev_ok[k, i] = ok[:, i, sdr]
            fwd_bad[k, i] = bad[:, sdr, i]
    M = E * N
    V = max(len(c) for c in goals)
    gh = np.zeros((M, V, 2), np.int64)
    for m, cells in enumerate(goals):
        arr = np.array([[c // DIM, c % DIM] for c in cells])
        gh[m, :len(cells)] = arr
        gh[m, len(cells):] = arr[-1]
    return dict(E=E, M=M, V=V, pos0=pos0.reshape(M, 2), sw=sw.reshape(M, T), gh=gh,
                fwd_ok=fwd_ok.reshape(M, T), rev_ok=rev_ok.reshape(M, T), fwd_bad=fwd_bad.reshape(M, T),
                regime=regime, h=h)


def link_model(regime):
    """(e[2] loss prob per state G/B, TM[2,2] transition, pi[2] stationary) for the sender's filter."""
    reg = REGIMES[regime]
    if reg.kind == "ge":
        pi_b, p_gb, p_bg = reg.ge_params()
        e = np.array([reg.e_good, reg.e_bad])
        TM = np.array([[1 - p_gb, p_gb], [p_bg, 1 - p_bg]])
        return e, TM, np.array([1 - pi_b, pi_b])
    if reg.kind == "iid":
        return np.array([reg.p, reg.p]), np.eye(2), np.array([1.0, 0.0])
    if reg.kind == "ideal":
        return np.array([0.0, 0.0]), np.eye(2), np.array([1.0, 0.0])
    raise ValueError(regime)


def greedy(pos, goal):
    """pos (..., 2), goal (..., 2) -> next pos. x first if |dx| >= |dy| and dx != 0, else y, else stay."""
    d = goal - pos
    ax, ay = np.abs(d[..., 0]), np.abs(d[..., 1])
    mx = (ax >= ay) & (ax > 0)
    my = ~mx & (ay > 0)
    nxt = pos.copy()
    nxt[..., 0] += np.where(mx, np.sign(d[..., 0]), 0)
    nxt[..., 1] += np.where(my, np.sign(d[..., 1]), 0)
    return nxt


# ----------------------------------------------------------------------------- simulation
FILTER_ARMS = ("RF", "RFB", "REFK", "REFKL")


def simulate(data, arm, param=None, K=3, record=False):
    """Run one arm. Returns per-episode J (E,), plus diagnostics. arm in:
    nocomm | PER | EoC | EoCR | RF | RFB | REFK | REFKL | REFU | REFC."""
    M, V = data["M"], data["V"]
    gh, sw, fo, ro = data["gh"], data["sw"], data["fwd_ok"], data["rev_ok"]
    rows = np.arange(M)
    pos = data["pos0"].copy()
    v = np.zeros(M, np.int64)                   # receiver's held version
    c = np.zeros(M, np.int64)                   # current version
    left = np.full(M, K if arm not in ("REFU",) else 10 ** 6)
    rew = np.zeros((M, T))
    sends = np.zeros(M, np.int64)
    stale = np.zeros(M)
    acked = np.zeros(M, np.int64)               # max ACKed version seen by the sender
    last_send_t = np.full(M, -10 ** 6)
    last_send_v = np.full(M, -1)
    prev_send = np.zeros(M, bool)
    prev_c = np.zeros(M, np.int64)
    prev_pos = pos.copy()
    ack_arr = np.zeros(M, bool)
    ack_val = np.zeros(M, np.int64)
    filt = arm in FILTER_ARMS
    if filt:
        e, TM, pi = link_model(data["regime"])
        b = np.zeros((M, 2, 2, V))
        b[:, :, :, 0] = pi[None, :, None] * pi[None, None, :]
    rec = dict(p_stale=[], true_stale=[], true_v_mass=[]) if record else None
    for t in range(T):
        if t >= 1:
            c = c + sw[:, t]
        # ---------------- sender decision at t
        if filt and t >= 1:
            # (a) evidence about step t-1: ACK (content = v_{t-1}) and receiver move (RF+B)
            likR = np.where(ack_arr[:, None], 1 - e[None, :], e[None, :])           # (M, 2)
            vmask = np.where(ack_arr[:, None], np.arange(V)[None, :] == ack_val[:, None], True)
            b = b * likR[:, None, :, None] * vmask[:, None, None, :]
            if arm == "RFB":
                pred = greedy(np.repeat(prev_pos[:, None, :], V, 1), gh)              # (M, V, 2)
                match = (pred == pos[:, None, :]).all(-1)
                b = b * np.where(match, 1.0, EPS_MOVE)[:, None, None, :]
            b = b / b.sum((1, 2, 3), keepdims=True)
            # (b) in-flight: own send at t-1 with version prev_c, delivered w.p. 1 - e(F)
            if prev_send.any():
                d = (1 - e)[None, :, None]                                             # (1, 2, 1)
                lt = (np.arange(V)[None, :] < prev_c[:, None]) & prev_send[:, None]    # (M, V)
                moved = (b * lt[:, None, None, :]).sum(-1) * d                         # (M, 2, 2)
                b = b - b * lt[:, None, None, :] * d[..., None]
                b[rows, :, :, prev_c] += np.where(prev_send[:, None, None], moved, 0.0)
            # (c) link transitions
            b = np.einsum("mfrv,fg->mgrv", b, TM)
            b = np.einsum("mfrv,rg->mfgv", b, TM)
        if filt and arm in ("REFK", "REFKL"):
            b = b * (np.arange(V)[None, :] == v[:, None])[:, None, None, :]
            if arm == "REFKL":
                Ft = data["fwd_bad"][:, t].astype(np.int64)
                b = b * (np.arange(2)[None, :] == Ft[:, None])[:, :, None, None]
            b = b / b.sum((1, 2, 3), keepdims=True)
        if filt:
            p_st = (b * (np.arange(V)[None, :] < c[:, None])[:, None, None, :]).sum((1, 2, 3))
            p_del = (b.sum((2, 3)) * (1 - e)[None, :]).sum(1)
            want = p_st * p_del >= param
            if record:
                rec["p_stale"].append(p_st.copy())
                rec["true_stale"].append(v < c)
                rec["true_v_mass"].append(b.sum((1, 2))[rows, v].copy())
        elif arm == "nocomm" or arm == "REFC":
            want = np.zeros(M, bool)
        elif arm == "PER":
            want = np.full(M, t >= 1 and t % param == 0)
        elif arm == "EoC":
            want = sw[:, t] & (t >= 1)
        elif arm == "EoCR":
            want = (acked < c) & ((last_send_v < c) | (t - last_send_t >= param))
        elif arm == "REFU":
            want = np.ones(M, bool)
        else:
            raise ValueError(arm)
        send = want & (left > 0)
        left -= send
        sends += send
        last_send_t = np.where(send, t, last_send_t)
        last_send_v = np.where(send, c, last_send_v)
        # ---------------- receiver move at t (uses v_t), reward
        vb = c if arm == "REFC" else v
        prev_pos = pos
        pos = greedy(pos, gh[rows, vb])
        rew[:, t] = (pos == gh[rows, c]).all(-1)
        stale += (vb < c)
        # ---------------- ACK emitted at t (content v_t), arrives at t + 1
        ack_arr = ro[:, t].copy()
        ack_val = v.copy()
        acked = np.where(ack_arr, np.maximum(acked, ack_val), acked)
        # ---------------- delivery of the fact packet sent at t
        v = np.where(send & fo[:, t], np.maximum(v, c), v)
        prev_send, prev_c = send, c.copy()
    E = data["E"]
    J = rew.mean(1).reshape(E, N).mean(1)
    out = dict(J=J, sends=sends.reshape(E, N).mean(1), stale=(stale / T).reshape(E, N).mean(1))
    if record:
        out["rec"] = {k: np.array(x) for k, x in rec.items()}
    return out


GRIDS = {"PER": [1, 2, 3, 4, 5, 6, 8, 10, 13, 20], "EoCR": [1, 2, 3, 4, 5, 6, 8, 10],
         "RF": [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]}
GRIDS["RFB"] = GRIDS["REFK"] = GRIDS["REFKL"] = GRIDS["RF"]
CAUSAL = ["PER", "EoC", "EoCR", "RF"]
ALL_ARMS = ["nocomm", "PER", "EoC", "EoCR", "RF", "RFB", "REFK", "REFKL", "REFU", "REFC"]
