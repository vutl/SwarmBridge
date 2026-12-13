"""A1-2 PRef step 0d simulator: finite-budget planning in full PRef with per-component (asymmetric) fact hazards
(ours; numpy; scripted). Design: a1-2-pref-design.md section 8 (pre-declared before any non-smoke run).

Environment as pref2/pref3 (step 0b/0c, observation setting L0): 7x7 grid, N = 3, T = 40, two competing facts per
sender, one budget K per sender, one packet per step, piggybacked receipts, one GE (or i.i.d.) forward link per
channel. Change: component k switches with its own hazard h_k (k = 0: x, k = 1: y), so every sender carries one fact
of each kind (channel (a, 0) = x of a - 1, channel (a, 1) = y of a + 1). With h_x = h_y the data and the arms
RF / RFB / REFK / REFKL / EoCR / nocomm / REFC reproduce pref3 exactly (tested).

Belief: the RF+B filter b(F, v, w) of pref3 (joint score S_joint); the receiver's believed other component w switches
with the hazard of that OTHER component (h_{1-k} for channel k). RF (W = 1) is kept for reference.

Arms (all capped at K sends, one packet per step):
- nocomm, REFC, EoCR(tau), RF(theta) / RFB(theta) (joint score: RF-J / RFB-J), REFK(theta), REFKL(theta);
- MYO(theta): score S_k (1 - h_k), send argmax if >= theta;
- LT((theta, H)): lifetime-aware priority S_k L_k(H_eff), L_k(H) = sum_{n=1..H} (1 - h_k)^n,
  H_eff = min(H, T - t - 1); send the argmax fact iff S_k L_k(H_eff) >= theta Lbar(H_eff), Lbar = L at the mean
  hazard (h_x + h_y) / 2. I.e. score S_k L_k / Lbar against theta: with h_x = h_y, LT = RFB-J (except no send at
  t = T - 1, which cannot change J); with H = 1 it ranks as MYO;
- LTB((theta, H)): LT with a budget-paced threshold theta ((T - t) / left) / (T / K);
- ROLL1 / ROLL2 (dict param): Monte Carlo rollout in the sender's model (see `rollout_q`), continuation = a tuned
  base policy acting on an open-loop reduced belief b(F, stale) per channel; proxy 'move' (default) or 'fresh'.
Scores are rounded to 1e-12; exact ties between facts go to fact 0 (pref3 convention); rollout ties go to SKIP.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pref2 as P2  # noqa: E402
from channel import REGIMES, draw_trace  # noqa: E402
from pref import link_model  # noqa: E402

DIM, N, T = P2.DIM, P2.N, P2.T
R_IDX, K_IDX, P_A, P_K, ACT = P2.R_IDX, P2.K_IDX, P2.P_A, P2.P_K, P2.ACT
greedy = P2.greedy
ROLL_STREAM = 31          # rollout random stream id (episode-independent of the true trace; see rollout_rng)


# ------------------------------------------------------------------ data
def make_data(seeds, hx, hy, regime="R5b4", eps=0.0):
    """As pref2.make_data, with hazard hx for x components (k = 0) and hy for y (k = 1). Same uniforms (CRN across
    hazards); with hx = hy the arrays equal pref2/pref3 exactly."""
    seeds = np.asarray(seeds, np.int64)
    E = len(seeds)
    hz = np.array([hx, hy], float)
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
        sw[e] = u < hz[None, :, None]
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
                hz=hz, eps=eps, seeds=seeds)


DATA_KEYS = ("pos0", "sw", "gv", "nu", "na", "ok_ch", "bad_ch", "seeds")


def slice_data(d, sl):
    out = dict(d)
    for k in DATA_KEYS:
        out[k] = d[k][sl]
    out["E"] = out["pos0"].shape[0]
    return out


# ------------------------------------------------------------------ helpers
def lifetime(h, H):
    """L(H) = sum_{n=1..H} (1 - h)^n, elementwise; H >= 0 integer (array ok)."""
    h = np.asarray(h, float)
    H = np.asarray(H, float)
    q = 1.0 - h
    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.where(h > 0, q * (1.0 - q ** H) / np.where(h > 0, h, 1.0), H)
    return L


def move_table(prev, new, eps):
    """P(observed move prev -> new | greedy target (tx, ty)) for all 7 x 7 targets, mixed with eps random actions.
    prev/new (..., 2) -> (..., 7, 7) indexed [tx, ty]. Equals pref2.greedy-based matching (tested)."""
    tx = np.arange(DIM)
    dx = tx[:, None] - prev[..., 0, None, None]                       # (..., 7, 1)
    dy = tx[None, :] - prev[..., 1, None, None]                       # (..., 1, 7)
    ax, ay = np.abs(dx), np.abs(dy)
    mx = (ax >= ay) & (ax > 0)
    my = ~mx & (ay > 0)
    gx = prev[..., 0, None, None] + np.where(mx, np.sign(dx), 0)
    gy = prev[..., 1, None, None] + np.where(my, np.sign(dy), 0)
    match = ((gx == new[..., 0, None, None]) & (gy == new[..., 1, None, None])).astype(float)
    if eps > 0:
        cand = np.clip(prev[..., None, :] + ACT, 0, DIM - 1)
        nact = (cand == new[..., None, :]).all(-1).sum(-1) / 5.0
        return (1 - eps) * match + eps * nact[..., None, None]
    return match


def move_lik_tab(prev, new, gvr, eps):
    """Same as pref2.move_lik for channels k = (0, 1) on the last-but-one axis: (E, 3, 2, V, 7)."""
    tab = move_table(prev, new, eps)                                  # (E, 3, 2, 7tx, 7ty)
    l0 = np.take_along_axis(tab[:, :, 0], gvr[:, :, 0, :, None], axis=2)                      # (E, 3, V, 7=w=ty)
    l1 = np.take_along_axis(np.swapaxes(tab[:, :, 1], -1, -2), gvr[:, :, 1, :, None], axis=2)  # (E, 3, V, 7=w=tx)
    return np.stack([l0, l1], 2)


FILTER = ("RF", "RFB", "REFK", "REFKL", "MYO", "LT", "LTB", "ROLL1", "ROLL2")
W7 = ("RFB", "MYO", "LT", "LTB", "ROLL1", "ROLL2")
H_REM = 10 ** 6


def lt_factor(hz, H, t):
    """L_k(H_eff) / Lbar(H_eff) per component; 0 at H_eff = 0 (last slot)."""
    Heff = min(H, T - t - 1)
    if Heff <= 0:
        return np.zeros(2)
    return lifetime(hz, Heff) / lifetime(np.mean(hz), Heff)


def base_scores(arm, prm, S, hz, t, left, K):
    """Score and eligibility of the threshold-type policies. S (..., 2) rounded joint score; left (...) budget.
    Returns (score (..., 2), elig (..., 2))."""
    if arm in ("RF", "RFB"):
        return S, S >= prm
    if arm == "MYO":
        sc = np.round(S * (1.0 - hz), 12)
        return sc, sc >= prm
    if arm in ("LT", "LTB"):
        th, H = prm
        sc = np.round(S * lt_factor(hz, H, t), 12)
        if arm == "LT":
            return sc, sc >= th
        thr = th * ((T - t) / np.maximum(left, 1)) / (T / K)
        return sc, sc >= np.asarray(thr)[..., None]
    raise ValueError(arm)


# ------------------------------------------------------------------ rollout (sender's model)
ROLL_BATCH = 768          # rows per rollout call (memory)


def rollout_rng(seeds, t, sub=0):
    """Rollout random stream for decision slot t of a chunk: seeded from the chunk's first episode seed, the chunk
    length, the stream id, t and a sub-batch id only. It never reads the true trace or future switches."""
    return np.random.default_rng([int(seeds[0]), ROLL_STREAM, int(t), len(seeds), int(sub)])


def sample_particles(bel, M, rng):
    """Systematic sampling of M particles per (row, channel) from bel (R, C, 2F, V, W); each row-channel's particles
    are then randomly permuted, so that the two channels are paired at random. Returns F, v, w (R, C, M)."""
    R, C, S2, V, W = bel.shape
    flat = bel.reshape(R * C, -1)
    n = flat.shape[1]
    cum = np.cumsum(flat, -1)
    cum = cum / cum[:, -1:]
    cum[:, -1] = 2.0                                                            # guard (u < 1)
    u = (np.arange(M)[None, :] + rng.random((R * C, 1))) / M
    off = np.arange(R * C)[:, None] * 3.0
    idx = np.searchsorted((cum + off).ravel(), (u + off).ravel(), side="right").reshape(R * C, M)
    idx = idx - np.arange(R * C)[:, None] * n
    idx = np.take_along_axis(idx, np.argsort(rng.random((R * C, M)), -1), -1)
    F = (idx // (V * W)).reshape(R, C, M)
    v = ((idx // W) % V).reshape(R, C, M)
    w = (idx % W).reshape(R, C, M)
    return F, v, w


def pair_scores(arm, prm, S0, S1, hz, tau, lft, K):
    """Continuation policy scores inside the rollout (no rounding; ties -> fact 0). Returns (sc0, sc1, thr)."""
    if arm in ("RF", "RFB"):
        return S0, S1, prm
    if arm == "MYO":
        return S0 * (1.0 - hz[0]), S1 * (1.0 - hz[1]), prm
    if arm in ("LT", "LTB"):
        th, H = prm
        L = lt_factor(hz, H, tau)
        thr = th if arm == "LT" else th * ((T - tau) / np.maximum(lft, 1)) / (T / K)
        return S0 * L[0], S1 * L[1], thr
    raise ValueError(arm)


def rollout_q(bel, gvk, cver, posr, left, t, hz, e_l, TM, eps, base, K, roots, rng, M=128, steps=1,
              proxy="move"):
    """Monte Carlo action values for R sender rows at decision slot t (sender's model, to the episode end).

    bel (R, 2ch, 2F, V, W): filter belief over (F_t, v_t, w_t) per channel; gvk (R, 2, V): values per version, with
    versions after the current one masked (-1, never read); cver (R, 2): current versions; posr (R, 2ch, 2xy):
    receiver positions at the start of t; left (R,): budget; hz (2,): hazard of component k; base = (arm, param):
    continuation policy (RFB / MYO / LT / LTB); roots (R, A1): root action codes (0 SKIP, 1 fact 0, 2 fact 1).
    steps 1: Q of each root action; steps 2 (open-loop two-step): second action in {base, SKIP, fact 0, fact 1},
    Q(root) = max over the second action.
    Model per particle: (F, v, w) drawn from bel; F follows the GE chain; the sender's own component k switches at
    hz[k] to a uniform different value; w switches at hz[1 - k]; receiver greedy toward (held value, w) in the
    channel's axis order (eps: uniform random action); reward proxy per channel and step = 1[receiver on (current
    value, w)] ('move') or 1[fresh] ('fresh'). The continuation acts on an open-loop reduced belief b(F, stale) per
    channel, updated only by its own sends and the path's switches (receipts and moves ignored). Common random
    numbers across actions (one draw per row, particle, channel and step). Returns Q (R, A1)."""
    R, _, _, V, _ = bel.shape
    hz = np.asarray(hz, float)
    ho = hz[::-1]
    Fp, vp, wp = sample_particles(bel, M, rng)
    heldp = np.take_along_axis(gvk, vp, -1)
    cvalp = np.take_along_axis(gvk, cver[..., None], -1)                        # (R, 2, 1)
    stalep = vp < cver[..., None]
    A1 = roots.shape[1]
    if steps == 1:
        r_code, s_code = roots, None
    else:
        r_code, s_code = np.repeat(roots, 4, axis=1), np.tile(np.array([-1, 0, 1, 2]), A1)
    A = r_code.shape[1]
    shp = (R, A, M)

    def bc(x, c, dt):
        return np.broadcast_to(x[:, c][:, None, :], shp).astype(dt)
    F = [bc(Fp, c, np.int8) for c in range(2)]
    held = [bc(heldp, c, np.int8) for c in range(2)]
    w = [bc(wp, c, np.int8) for c in range(2)]
    stale = [bc(stalep, c, bool) for c in range(2)]
    cval = [bc(cvalp, c, np.int8) for c in range(2)]
    px = [np.broadcast_to(posr[:, c, 0][:, None, None], shp).astype(np.int8) for c in range(2)]
    py = [np.broadcast_to(posr[:, c, 1][:, None, None], shp).astype(np.int8) for c in range(2)]
    lft = np.broadcast_to(left[:, None, None], shp).astype(np.int16)
    bv = bel.sum(-1)                                                            # (R, 2, 2F, V)
    stm = (np.arange(V) < cver[..., None])[:, :, None, :]
    # reduced belief: only b(F, stale = 1) is path dependent; the F marginal pF evolves exogenously (pF TM^n)
    pF = np.zeros((R, 2, T - t + 1, 2))
    pF[:, :, 0] = bv.sum(-1)
    for n in range(1, T - t + 1):
        pF[:, :, n] = pF[:, :, n - 1] @ TM
    pF = pF.astype(np.float32)
    st1 = (bv * stm).sum(-1)                                                    # (R, 2, 2F)
    bs = [[np.broadcast_to(st1[:, c, f][:, None, None], shp).astype(np.float32) for f in range(2)] for c in range(2)]
    e0, e1 = float(e_l[0]), float(e_l[1])
    d0, d1 = 1.0 - e0, 1.0 - e1
    root_s = [(r_code == 1)[:, :, None], (r_code == 2)[:, :, None]]
    if s_code is not None:
        fx = (s_code >= 0)[None, :, None]
        sec_s = [(s_code == 1)[None, :, None], (s_code == 2)[None, :, None]]
    barm, bprm = base
    total = np.zeros(shp, np.int16)
    L = T - t
    nU = 8 if eps > 0 else 6
    for j in range(L):
        tau = t + j
        # ---- action: root action, (two-step: fixed second action), then the continuation policy
        if j == 0:
            snd = [np.broadcast_to(root_s[0], shp), np.broadcast_to(root_s[1], shp)]
        else:
            S0 = bs[0][0] * d0 + bs[0][1] * d1
            S1 = bs[1][0] * d0 + bs[1][1] * d1
            sc0, sc1, thr = pair_scores(barm, bprm, S0, S1, hz, tau, lft, K)
            el0, el1 = sc0 >= thr, sc1 >= thr
            s0 = el0 & (~el1 | (sc0 >= sc1))
            snd = [s0, el1 & ~s0]
            if j == 1 and s_code is not None:
                snd = [np.where(fx, sec_s[c], snd[c]) for c in range(2)]
        can = lft >= 1
        snd = [snd[0] & can, snd[1] & can]
        U = rng.random((nU, 2, R, 1, M), dtype=np.float32)
        # ---- receivers move toward (held value, w); reward proxy
        for c in range(2):
            tx, ty = (held[0], w[0]) if c == 0 else (w[1], held[1])
            dx, dy = tx - px[c], ty - py[c]
            ax, ay = np.abs(dx), np.abs(dy)
            mx = (ax >= ay) & (ax > 0)
            my = ~mx & (ay > 0)
            nx = px[c] + np.sign(dx) * mx
            ny = py[c] + np.sign(dy) * my
            if eps > 0:
                ae = (U[7, c] * 5).astype(np.int64)
                rx = np.clip(px[c] + ACT[ae, 0], 0, DIM - 1).astype(np.int8)
                ry = np.clip(py[c] + ACT[ae, 1], 0, DIM - 1).astype(np.int8)
                rnd = U[6, c] < eps
                nx, ny = np.where(rnd, rx, nx), np.where(rnd, ry, ny)
            px[c], py[c] = nx, ny
        if proxy == "move":
            total += ((px[0] == cval[0]) & (py[0] == w[0])).astype(np.int16)
            total += (px[1] == w[1]) & (py[1] == cval[1])
        else:
            total += (~stale[0]).astype(np.int16) + ~stale[1]
        if j == L - 1:
            break
        # ---- delivery (lag 1), continuation belief, exogenous transitions (CRN)
        for c in range(2):
            sc_ = snd[c]
            dv = sc_ & (U[0, c] >= np.where(F[c] > 0, e1, e0))
            held[c] = np.where(dv, cval[c], held[c])
            stale[c] = stale[c] & ~dv
            a0, a1 = bs[c][0], bs[c][1]
            if sc_.any():                                                       # stale mass delivered w.p. 1 - e_F
                a0 = np.where(sc_, a0 * np.float32(e0), a0)
                a1 = np.where(sc_, a1 * np.float32(e1), a1)
            bs[c][0] = a0 * np.float32(TM[0, 0]) + a1 * np.float32(TM[1, 0])
            bs[c][1] = a0 * np.float32(TM[0, 1]) + a1 * np.float32(TM[1, 1])
            F[c] = (U[1, c] < np.where(F[c] > 0, TM[1, 1], TM[0, 1])).astype(np.int8)
            nw = (U[3, c] * (DIM - 1)).astype(np.int8)
            w[c] = np.where(U[2, c] < ho[c], nw + (nw >= w[c]), w[c]).astype(np.int8)
            swc = U[4, c] < hz[c]
            nc = (U[5, c] * (DIM - 1)).astype(np.int8)
            cval[c] = np.where(swc, nc + (nc >= cval[c]), cval[c]).astype(np.int8)
            stale[c] = stale[c] | swc
            for f in range(2):                                                  # switch: all mass stale
                bs[c][f] = np.where(swc, pF[:, c, j + 1, f][:, None, None], bs[c][f])
        lft = lft - (snd[0] | snd[1])
    Q = total.mean(2)                                                           # (R, A)
    if s_code is not None:
        Q = Q.reshape(R, A1, 4).max(-1)
    return Q


# ------------------------------------------------------------------ simulator
def simulate(data, arm, param=None, K=4, joint=True, record=False, record_sends=False, timing=None,
             record_cal=False, w_hz=None):
    """arm in nocomm, REFC, EoCR, RF, RFB, REFK, REFKL, MYO, LT, LTB, ROLL1, ROLL2. joint applies to RF / RFB
    (False = product score, for the pref3 reproduction test). ROLL param: dict(base=(arm, prm), M, proxy).
    record: per-fact sends / stale statistics and budget allocation; timing: dict filled with wall times;
    record_cal: the filter's P(stale), the true stale bit and the belief mass on the receiver's true held other
    component at every decision (tests); w_hz: override of the w-switching hazard per channel k (tests only;
    default hz[1 - k], the other component's hazard)."""
    E, V, eps = data["E"], data["V"], data["eps"]
    gv, sw, okc, badc = data["gv"], data["sw"], data["ok_ch"], data["bad_ch"]
    hz = data["hz"]
    ei = np.arange(E)[:, None, None]
    ai = np.arange(N)[None, :, None]
    pos = data["pos0"].copy()
    hv = np.zeros((E, N, 2), np.int64)
    c = np.zeros((E, N, 2), np.int64)
    filt = arm in FILTER
    roll = arm in ("ROLL1", "ROLL2")
    left = np.full((E, N), float(K))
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
    prev_pos = pos.copy()
    vr = np.arange(V)
    gvr = gv[:, R_IDX, K_IDX]                                                   # (E, 3, 2, V) channel values
    t_start = time.perf_counter()
    t_roll, n_roll = 0.0, 0
    if filt:
        e_l, TM, pi = link_model(data["regime"])
        dS = 1 - e_l
        W = DIM if arm in W7 else 1
        b = np.zeros((E, N, 2, 2, V, W))
        b[..., 0, :] = pi[:, None] / W
        if W > 1:
            ho = hz[::-1] if w_hz is None else np.asarray(w_hz, float)        # other component's hazard
            WT = np.stack([(1 - h) * np.eye(W) + (h / (W - 1)) * (1 - np.eye(W)) for h in ho])   # (2k, W, W)
    send_log = np.zeros((E, N, 2, T), bool) if (record or record_sends) else None
    stale_log = np.zeros((E, N, 2, T), bool) if record else None
    left_log = np.zeros((E, N, T)) if record else None
    cal = dict(p_stale=[], true_stale=[], p_w_true=[]) if record_cal else None
    for t in range(T):
        if t >= 1:
            c = c + sw[:, :, :, t]
        c_ch = c[:, R_IDX, K_IDX]
        hv_ch = hv[:, R_IDX, K_IDX]
        # ---------------- sender information state (pref3 order: receipt, move, own send, GE, w)
        if filt and t >= 1:
            ra = rec_arr
            if ra.any():
                b = b * np.where(ra[..., None], vr == rec_val[..., None], True)[:, :, :, None, :, None]
            if W > 1:
                b = b * move_lik_tab(prev_pos[:, R_IDX], pos[:, R_IDX], gvr, eps)[:, :, :, None, :, :]
            b = b / b.sum((3, 4, 5), keepdims=True)
            if sent_prev.any():
                d = dS[None, None, None, :, None, None]
                lt = ((vr < c_prev[..., None]) & sent_prev[..., None])[:, :, :, None, :, None]
                moved = (b * lt).sum(4) * d[..., 0, :]
                b = b - b * lt * d
                onehot = (vr == c_prev[..., None])[:, :, :, None, :, None]
                b = b + np.where(sent_prev[..., None, None, None], moved[:, :, :, :, None, :] * onehot, 0.0)
            b0, b1 = b[:, :, :, 0], b[:, :, :, 1]
            b = np.stack([b0 * TM[0, 0] + b1 * TM[1, 0], b0 * TM[0, 1] + b1 * TM[1, 1]], 3)
            if W > 1:
                b = np.stack([b[:, :, k] @ WT[k] for k in range(2)], 2)
        if filt and arm == "REFKL":                     # privileged: true current F (pref3 order)
            Ft = badc[:, :, :, t].astype(np.int64)
            b = b * (np.arange(2) == Ft[..., None])[..., None, None]
            b = b / b.sum((3, 4, 5), keepdims=True)
        if filt and arm in ("REFK", "REFKL"):           # privileged: true held version
            b = b * (vr == hv_ch[..., None])[:, :, :, None, :, None]
            b = b / b.sum((3, 4, 5), keepdims=True)
        bd = b if filt else None
        if record:
            left_log[..., t] = left
        # ---------------- decision
        if filt:
            bv = bd.sum(5)
            stl = (vr < c_ch[..., None])[:, :, :, None, :]
            if record_cal:
                cal["p_stale"].append((bv * stl).sum((3, 4)))
                cal["true_stale"].append(hv_ch < c_ch)
                if W > 1:                                      # true held value of the receiver's other component
                    wv = gv[ei, R_IDX[None], (1 - K_IDX)[None], hv[ei, R_IDX[None], (1 - K_IDX)[None]]]
                    cal["p_w_true"].append(np.take_along_axis(bd.sum((3, 4)), wv[..., None], -1)[..., 0])
            if joint or arm not in ("RF", "RFB", "REFK", "REFKL"):
                S = np.round((bv * stl * dS[:, None]).sum((3, 4)), 12)
            else:
                p_st = (bv * stl).sum((3, 4))
                p_del = (bv.sum(4) * dS).sum(3)
                S = np.round(p_st * p_del, 12)
            if arm in ("REFK", "REFKL"):
                elig, pri = S >= param, S
            elif not roll:
                pri, elig = base_scores(arm, param, S, hz, t, left, K)
            else:
                elig = np.zeros((E, N, 2), bool)
                pri = np.zeros((E, N, 2))
                act_rows = (left >= 1 - 1e-9) & (S > 0).any(-1)
                if act_rows.any():
                    tr0 = time.perf_counter()
                    re, ra_ = np.nonzero(act_rows)
                    Sa = S[re, ra_] > 0
                    both = Sa.all(1)
                    best = np.zeros(len(re), np.int64)
                    posc = pos[:, R_IDX]
                    gk_all = np.where(vr <= c_ch[..., None], gvr, -1)
                    for g, sel in enumerate((both, ~both)):      # roots: (SKIP, f0, f1) or (SKIP, the stale fact)
                        ii_all = np.nonzero(sel)[0]
                        for bi, i0 in enumerate(range(0, len(ii_all), ROLL_BATCH)):
                            ii = ii_all[i0:i0 + ROLL_BATCH]
                            e_, a_ = re[ii], ra_[ii]
                            if g == 0:
                                roots = np.tile(np.array([0, 1, 2]), (len(ii), 1))
                            else:
                                roots = np.stack([np.zeros(len(ii), np.int64), np.where(Sa[ii, 0], 1, 2)], 1)
                            Q = rollout_q(b[e_, a_], gk_all[e_, a_], c_ch[e_, a_], posc[e_, a_], left[e_, a_], t,
                                          hz, e_l, TM, eps, param["base"], K, roots,
                                          rollout_rng(data["seeds"], t, 1000 * g + bi), M=param.get("M", 128),
                                          steps=2 if arm == "ROLL2" else 1, proxy=param.get("proxy", "move"))
                            Q = np.round(Q, 9)
                            best[ii] = roots[np.arange(len(ii)), np.argmax(Q, 1)]     # ties -> SKIP first
                    for kk in range(2):
                        elig[re, ra_, kk] = best == kk + 1
                        pri[re, ra_, kk] = (best == kk + 1).astype(float)
                    t_roll += time.perf_counter() - tr0
                    n_roll += len(re)
        elif arm in ("nocomm", "REFC"):
            elig = np.zeros((E, N, 2), bool)
            pri = np.zeros((E, N, 2))
        elif arm == "EoCR":
            elig = (acked < c_ch) & ((last_v < c_ch) | (t - last_t >= param))
            pri = -last_t + np.array([0.5, 0.0])
        else:
            raise ValueError(arm)
        pri = np.where(elig, pri, -np.inf)
        kbest = np.argmax(pri, -1)
        do = elig.any(-1) & (left >= 1 - 1e-9)
        send = np.zeros((E, N, 2), bool)
        send[np.arange(E)[:, None], np.arange(N)[None, :], kbest] = do
        left -= do
        sends += do
        if send_log is not None:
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
        if record:
            stale_log[..., t] = hb < c                                         # [e, receiver, component]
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
        out.update(fact_stats(send_log, stale_log, left_log))
    if record_sends:
        out["send_log"] = send_log
    if record_cal:
        out["cal"] = {k2: np.array(x) for k2, x in cal.items()}                # (T, E, 3, 2)
    if timing is not None:
        timing["wall_s"] = timing.get("wall_s", 0.0) + time.perf_counter() - t_start
        timing["roll_s"] = timing.get("roll_s", 0.0) + t_roll
        timing["n_roll"] = timing.get("n_roll", 0) + n_roll
        timing["n_dec"] = timing.get("n_dec", 0) + E * N * T
    return out


def fact_stats(send_log, stale_log, left_log):
    """Per-episode statistics. Fact k = component k (k = 0: x, k = 1: y). send_log (E, 3, 2, T) per channel
    (a, k); stale_log (E, 3, 2, T) per (receiver, component); left_log (E, 3, T)."""
    E = send_log.shape[0]
    out = {}
    out["sends_k"] = send_log.sum(-1).mean(1)                                   # (E, 2) sends per sender per fact
    out["stale_k"] = stale_log.mean((1, 3))                                     # (E, 2) stale fraction per fact
    st = stale_log.astype(np.int8)
    starts = np.concatenate([st[..., :1], np.clip(np.diff(st, axis=-1), 0, 1)], -1).sum((1, 3))   # runs per fact
    out["stale_runs_k"] = starts                                                # (E, 2)
    out["stale_steps_k"] = st.sum((1, 3))                                       # (E, 2)
    q = send_log.sum((1, 2)).reshape(E, 4, T // 4).sum(-1)                      # (E, 4) sends per quarter
    out["sends_q"] = q
    out["left_t"] = left_log[:, :, [10, 20, 30]].mean(1)                        # (E, 3) budget left at t 10/20/30
    return out


def run_chunked(data, arm, param, K, chunk=1000, **kw):
    E = data["E"]
    outs = [simulate(slice_data(data, slice(i, i + chunk)), arm, param, K, **kw) for i in range(0, E, chunk)]
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}


THETAS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
THETAS_LT = THETAS + [1.1, 1.3]          # LT score S_k L_k / Lbar can exceed 1 for the slow fact
HS_LT = [5, 10, 20, H_REM]
EOCR_GRID = [1, 2, 3, 4, 6, 8, 10, 15]
