"""A-D secondary study: on-demand sensing (PROBE) competing with SEND / SKIP (design a1-2-pref-design.md section 9,
redesigned 15/12; pre-declaration draft reports/phases/2026-12-15_cisdm/pref6-prereg.md). pref4 / pref5 are imported
and left unchanged.

Model (one action per sender and slot: SKIP, SEND_k, PROBE_k):
- PROBE_k occupies the slot (no fact is sent by that sender in that slot) and costs kappa_p of the prober's budget.
- Forward leg: the probe is decoded iff the forward link of channel (a, k) delivers in slot t, with the SAME uniform as a
  fact packet (data ok_ch). Not decoded, it is detected (pilot) with probability d_F (d_B in Bad, d_G in Good; d_G = 0
  by default, which makes the section 9b formula and the 'no Bad report when d_B = 0' test hold; section 9b text says
  Good probes are always detected, which only matters for the e_good = 0.01 not-decoded case).
- Reverse leg: the receiver r = R_IDX[a, k] replies in the same slot over the reverse link r -> a, which is the forward
  link of the partner channel (P_A, P_K) (state R_t = bad_ch[P_A, P_K, t]; independent GE chain, no reciprocity); the
  reply is lost with probability e_{R_t} (own uniform stream). A responder with less than kappa_r budget left does not
  reply; a reply costs it kappa_r.
- Outcome at t + 1 (or t + 2, variant 'delay 2'): G (decoded, reply arrived), B (detected not decoded, reply arrived),
  N (nothing). P(N | F, R) = 1 - [(1 - e_F) + e_F d_F] (1 - e_R).
- Reply content: the receiver's held version v of component k and its held other component w at the probe slot
  (pre-delivery, the time index of a receipt).
- Probe kinds (information the sender's filter uses): L = link only (conditions on the outcome likelihood P(o | F, R));
  K = knowledge only (conditions on (v, w) when a reply arrives; an ABLATION whose two legs are delivered with the
  stationary mean link reliability independently of the link states, so arrival carries no link information and the
  filter is exact Bayes); J = joint (both; the physical probe). L and K map onto the F and (v, w) parts of the
  16/12 privileged decomposition.

Filter: `Filter6` keeps the joint b(F, R, v, w) per (episode, sender, channel) with pref5's operations plus the R chain
(receipt arrival multiplies by 1 - e_R: missing receipts stay uninformative, missing-at-random) and exact conditioning
on probe outcomes. Rows never conditioned on a probe outcome decide with pref5's Filter (identical (F, v, w) marginal;
this keeps 'never' bit-identical to pref5 C0c). Delay 2 is exact: the conditioned copy is propagated alongside and
swapped in one step later.

Sensing policies on top of the C0c send policy (ROLL1, observation-aware continuation, pref5):
  never | periodic(P) | ut(var F|v, lo, hi, cooldown cd = 2) | evsi (myopic value of sample information with C0c rollout values, CRN) |
  roll (ROLL1 over {SKIP, SEND_k, PROBE_k}: the probe outcome is sampled per particle and updates the continuation
  belief). A probe is only allowed when the sender can still send afterwards (left - kappa_p >= 1): a probe that
  removes all future sends cannot change J (weakly dominated).
Reduced exact DP: PRef-mini (pref_mini.py: one sender, one receiver, two facts, belief over (F, s1, s2)) extended with
PROBE (reverse leg i.i.d. with loss e_rev, so the belief stays 8-dimensional); exact OPT with probes and exact
evaluation of the never / periodic / ut / evsi rules there.
"""
from __future__ import annotations

import functools
import itertools
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pref4 as P4  # noqa: E402
import pref5 as P5  # noqa: E402
import pref_mini as PM  # noqa: E402
from pref import link_model  # noqa: E402

DIM, N, T = P4.DIM, P4.N, P4.T
R_IDX, K_IDX, P_A, P_K, ACT = P4.R_IDX, P4.K_IDX, P4.P_A, P4.P_K, P4.ACT
KINDS = {"L": (True, False), "K": (False, True), "J": (True, True)}
O_N, O_G, O_B = 0, 1, 2
PROBE_DEFAULT = dict(kind="J", kp=1.0 / 16, kr=0.0, dB=0.0, dG=0.0, delay=1, budget="strict")
# budget strict: a send needs left >= 1 (as section 9; with an integer K the first probe then costs a whole send);
# credit: a send needs left > 0 (the last send may overdraw by < 1), so probe costs are proportional. Without
# probes both are identical (integer budgets).
# 'dither': strict rule with initial budget K + U, U ~ Uniform[0, 1) per (episode, agent): without probes identical to
# strict (floor(K + U) = K); a cumulative probe spend s < 1 costs one send with probability s, i.e. the probe cost is
# proportional in expectation (strict: the first probe costs a send; credit: probes are free until s reaches 1).
def budget_offsets(seeds):
    """Dithered budget offsets U ~ Uniform[0, 1) per (episode, agent), stream [seed, 63]."""
    return np.stack([np.random.default_rng([int(s), 63]).random(N) for s in seeds])


def eff_budget(left, credit):
    """Budget as seen by send decisions: number of sends still possible (credit: ceil, strict: floor)."""
    return np.ceil(left - 1e-9) if credit else np.floor(left + 1e-9)
POLICIES = ("never", "periodic", "ut", "evsi", "roll")


# ------------------------------------------------------------------ probe physics
def probe_uniforms(seeds):
    """Ud (pilot detection) and Ur (reply loss), each (E, N, 2, T), from the episode seed only (CRN across arms)."""
    E = len(seeds)
    Ud = np.zeros((E, N, 2, T))
    Ur = np.zeros((E, N, 2, T))
    for e, s in enumerate(seeds):
        Ud[e] = np.random.default_rng([int(s), 61]).random((N, 2, T))
        Ur[e] = np.random.default_rng([int(s), 62]).random((N, 2, T))
    return Ud, Ur


def outcome_probs(e_l, dB, dG=0.0):
    """P(o | F, R), shape (3, 2, 2), o = N, G, B."""
    P = np.zeros((3, 2, 2))
    d = (dG, dB)
    for F in range(2):
        for R in range(2):
            rep = 1.0 - e_l[R]
            P[O_G, F, R] = (1.0 - e_l[F]) * rep
            P[O_B, F, R] = e_l[F] * d[F] * rep
            P[O_N, F, R] = 1.0 - P[O_G, F, R] - P[O_B, F, R]
    return P


def stationary(TM):
    """Stationary distribution of the 2-state GE chain (i.i.d.: TM = eye -> state 0)."""
    a, b = float(TM[0, 1]), float(TM[1, 0])
    return np.array([1.0, 0.0]) if a + b == 0 else np.array([b / (a + b), a / (a + b)])


def k_leg_prob(e_l, TM):
    """Per-leg delivery probability of a K-kind probe: the stationary mean link reliability. K kind is a
    knowledge-only ablation whose arrival is independent of the link states, so that ignoring arrival in the filter
    is exact Bayes (with state-dependent arrival, ignoring it would not be a valid information set)."""
    return float((stationary(TM) * (1.0 - np.asarray(e_l))).sum())


def probe_outcome_k(Ud, Ur, pk, can_reply):
    """K-kind outcome: forward leg delivered iff Ud < pk, reply iff Ur < pk (state-independent)."""
    attempt = (Ud < pk) & can_reply
    rep = attempt & (Ur < pk)
    return np.where(rep, O_G, O_N), attempt


def probe_outcome(dec, bad, R_bad, Ud, Ur, e_l, dB, dG, can_reply):
    """Physical outcome of probes (all arrays same shape): dec = forward uniform >= e_F (= ok_ch), bad = F_t, R_bad =
    R_t. Returns (outcome, replied-attempt) where the attempt (receiver got the probe and had budget) is what the
    responder pays for."""
    det = ~dec & (Ud < np.where(bad, dB, dG))
    attempt = (dec | det) & can_reply
    rep = attempt & (Ur >= np.where(R_bad, e_l[1], e_l[0]))
    o = np.where(dec & rep, O_G, np.where(det & rep, O_B, O_N))
    return o, attempt


def probe_likelihood(o, kind, Pout, v_rep, w_rep, V, W):
    """Likelihood factors (n, 2F, 2R, V, W) for n probed rows with outcomes o (n,), reply contents v_rep, w_rep (n,)."""
    link, know = KINDS[kind]
    n = len(o)
    L = np.ones((n, 2, 2, V, W))
    if link:
        L = L * Pout[o][:, :, :, None, None]
    if know:
        rep = o != O_N
        mv = (np.arange(V)[None, :] == v_rep[:, None])[:, None, None, :, None]
        mw = (np.arange(W)[None, :] == w_rep[:, None])[:, None, None, None, :]
        L = np.where(rep[:, None, None, None, None], L * mv * mw, L)
    return L


# ------------------------------------------------------------------ filter with the reverse chain
class Filter6:
    """b(F, R, v, w) per (episode, sender, channel): shape (E, N, 2, 2F, 2R, V, W). pref5.Filter operations with an R
    axis, receipt-arrival likelihood on R, exact probe conditioning, exact delay-2 via a propagated conditioned copy."""

    def __init__(self, E, V, regime, hz, eps, W):
        self.e_l, self.TM, pi = link_model(regime)
        self.dS = 1 - self.e_l
        self.W, self.eps, self.hz = W, eps, np.asarray(hz, float)
        self.vr = np.arange(V)
        self.b = np.zeros((E, N, 2, 2, 2, V, W))
        self.b[..., 0, :] = (pi[:, None] * pi[None, :])[:, :, None] / W
        if W > 1:
            ho = self.hz[::-1]
            self.WT = np.stack([(1 - h) * np.eye(W) + (h / (W - 1)) * (1 - np.eye(W)) for h in ho])
        self.bsh = None                       # delay-2 conditioned copy
        self.pend = np.zeros((E, N, 2), bool)

    def _obs_ops(self, b, rec_arr, rec_val, L):
        if rec_arr.any():
            b = b * np.where(rec_arr[..., None], self.vr == rec_val[..., None], True)[:, :, :, None, None, :, None]
            b = b * np.where(rec_arr[..., None], self.dS[None, None, None, :], 1.0)[:, :, :, None, :, None, None]
        if L is not None:
            b = b * L
        return b

    @staticmethod
    def _norm(b):
        return b / b.sum((3, 4, 5, 6), keepdims=True)

    def observe(self, rec_arr, rec_val, prev_pos, pos, gvr, lik_rows=None, lik=None, delay=1):
        """lik_rows (E, N, 2) bool, lik (n, 2, 2, V, W): probe outcomes of the previous slot. delay 1: conditioned now;
        delay 2: a conditioned copy is made now and swapped in at the next observe. Returns rows conditioned now."""
        L = None
        if self.W > 1:
            L = P4.move_lik_tab(prev_pos[:, R_IDX], pos[:, R_IDX], gvr, self.eps)[:, :, :, None, None, :, :]
        self.b = self._norm(self._obs_ops(self.b, rec_arr, rec_val, L))
        now = np.zeros(self.pend.shape, bool)
        if self.pend.any():
            bs = self._norm(self._obs_ops(self.bsh, rec_arr, rec_val, L))
            self.b = np.where(self.pend[..., None, None, None, None], bs, self.b)
            now |= self.pend
            self.pend = np.zeros_like(self.pend)
            self.bsh = None
        if lik_rows is not None and lik_rows.any():
            cond = self.b.copy()
            cond[lik_rows] = cond[lik_rows] * lik
            cond = self._norm(cond)
            if delay == 1:
                self.b = cond
                now |= lik_rows
            else:
                self.bsh = cond
                self.pend = lik_rows.copy()
        return now

    def _pred_ops(self, b, sent_prev, c_prev):
        vr, TM = self.vr, self.TM
        if sent_prev.any():
            d = self.dS[None, None, None, :, None, None, None]
            lt = ((vr < c_prev[..., None]) & sent_prev[..., None])[:, :, :, None, None, :, None]
            moved = (b * lt).sum(5) * self.dS[None, None, None, :, None, None]
            b = b - b * lt * d
            onehot = (vr == c_prev[..., None])[:, :, :, None, None, :, None]
            b = b + np.where(sent_prev[..., None, None, None, None], moved[:, :, :, :, :, None, :] * onehot, 0.0)
        b0, b1 = b[:, :, :, 0], b[:, :, :, 1]
        b = np.stack([b0 * TM[0, 0] + b1 * TM[1, 0], b0 * TM[0, 1] + b1 * TM[1, 1]], 3)
        r0, r1 = b[:, :, :, :, 0], b[:, :, :, :, 1]
        b = np.stack([r0 * TM[0, 0] + r1 * TM[1, 0], r0 * TM[0, 1] + r1 * TM[1, 1]], 4)
        if self.W > 1:
            b = np.stack([b[:, :, k] @ self.WT[k] for k in range(2)], 2)
        return b

    def predict(self, sent_prev, c_prev):
        self.b = self._pred_ops(self.b, sent_prev, c_prev)
        if self.bsh is not None:
            self.bsh = self._pred_ops(self.bsh, sent_prev, c_prev)

    def marginal(self):
        return self.b.sum(4)


# ------------------------------------------------------------------ rollout with probe roots
def _qnorm(qc):
    P5._qnorm(qc)


def _q_move(qc, lf, ls):
    for f in range(2):
        qc[f][0] = qc[f][0] * lf
        qc[f][1] = qc[f][1] * ls
    _qnorm(qc)


def _q_deliver(qc, sc_, e0, e1):
    if sc_.any():
        for f, ef in ((0, e0), (1, e1)):
            mv = np.where(sc_, qc[f][1] * np.float32(1 - ef), 0)
            qc[f][1] = qc[f][1] - mv
            qc[f][0] = qc[f][0] + mv


def _q_receipt(qc, rc, stale_c):
    if rc.any():
        for f in range(2):
            qc[f][0] = np.where(rc & stale_c, 0, qc[f][0])
            qc[f][1] = np.where(rc & ~stale_c, 0, qc[f][1])
        _qnorm(qc)


def _q_tm(qc, TM):
    a = [[qc[0][s], qc[1][s]] for s in range(2)]
    for s in range(2):
        qc[0][s] = a[s][0] * np.float32(TM[0, 0]) + a[s][1] * np.float32(TM[1, 0])
        qc[1][s] = a[s][0] * np.float32(TM[0, 1]) + a[s][1] * np.float32(TM[1, 1])


def _q_switch(qc, swc):
    for f in range(2):
        qc[f][1] = np.where(swc, qc[f][0] + qc[f][1], qc[f][1])
        qc[f][0] = np.where(swc, 0, qc[f][0])


def rollout6(bel, bel6, gvk, cver, posr, left, t, hz, e_l, TM, eps, base, K, roots, rng, M=128, proxy="move",
             psi=None, rng_obs=None, rng_probe=None, kind="J", kp=0.0, dB=0.0, dG=0.0, delay=1, credit=False):
    """pref5.rollout5 (imag 'obs', steps 1, hazard w switch) with probe roots: 3 = PROBE channel 0, 4 = PROBE channel 1.
    Particles (F, v, w) are drawn exactly as rollout5 (same rng); R | (F, v, w) from bel6 (R, 2, 2F, 2R, V, W) and the
    probe uniforms from rng_probe (so send roots are unchanged). A probe root sends nothing at t, spends kp, samples the
    outcome per particle from its (F, R) and updates the continuation belief q(F, stale) at t + 1 (delay 1) or t + 2
    (delay 2, via a propagated conditioned copy): link kinds multiply q by P(o | F) (R marginalised with b(R | F) at
    the decision), knowledge kinds reveal the particle's stale bit when a reply arrives. Budget is float."""
    R, _, _, V, _ = bel.shape
    hz = np.asarray(hz, float)
    ho = hz[::-1]
    Fp, vp, wp = P4.sample_particles(bel, M, rng)
    heldp = np.take_along_axis(gvk, vp, -1)
    cvalp = np.take_along_axis(gvk, cver[..., None], -1)
    stalep = vp < cver[..., None]
    r_code = roots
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
    lft = np.broadcast_to(left[:, None, None], shp).astype(np.float64)
    bv = bel.sum(-1)
    stm = (np.arange(V) < cver[..., None])[:, :, None, :]
    st1 = (bv * stm).sum(-1)
    fr = bv.sum(-1) - st1
    q = [[[np.broadcast_to(x[:, c, f][:, None, None], shp).astype(np.float32).copy() for x in (fr, st1)]
          for f in range(2)] for c in range(2)]
    e0, e1 = float(e_l[0]), float(e_l[1])
    d0, d1 = 1.0 - e0, 1.0 - e1
    root_s = [(r_code == 1)[:, :, None], (r_code == 2)[:, :, None]]
    root_p = [(r_code == 3)[:, :, None], (r_code == 4)[:, :, None]]
    has_probe = bool((r_code >= 3).any())
    link, know = KINDS[kind]
    if has_probe:
        ri = np.arange(R)[:, None]
        ci = np.arange(2)[None, :, None]
        den = bel6.sum(3)
        p1 = np.where(den > 0, bel6[:, :, :, 1] / np.where(den > 0, den, 1.0), 0.0)        # (R, 2, 2F, V, W)
        pr1 = p1[ri[..., None], ci, Fp, vp, wp]                                                # (R, 2, M)
        Rp = rng_probe.random((R, 2, M)) < pr1
        Up = rng_probe.random((3, R, 2, M))
        bRF = bel6.sum((4, 5))                                                                 # (R, 2, 2F, 2R)
        bRF = bRF / np.maximum(bRF.sum(-1, keepdims=True), 1e-300)
        Pout = outcome_probs(e_l, dB, dG)
        Po = np.einsum("ofr,ncfr->ncof", Pout, bRF).astype(np.float32)                        # (R, 2, 3, 2F)
        pk2 = k_leg_prob(e_l, TM) ** 2
        q_sh = None
    barm, bprm = base
    total = np.zeros(shp, np.int16)
    L = T - t
    nU = 8 if eps > 0 else 6
    vals = np.arange(DIM, dtype=np.int8)
    for j in range(L):
        tau = t + j
        if has_probe and delay == 2 and j == 2 and q_sh is not None:
            q = q_sh
            q_sh = None
        qs = [q] + ([q_sh] if has_probe and q_sh is not None else [])
        if j == 0:
            snd = [np.broadcast_to(root_s[0], shp), np.broadcast_to(root_s[1], shp)]
        else:
            S0 = q[0][0][1] * d0 + q[0][1][1] * d1
            S1 = q[1][0][1] * d0 + q[1][1][1] * d1
            sc0, sc1, thr = P4.pair_scores(barm, bprm, S0, S1, hz, tau, eff_budget(lft, credit), K)
            el0, el1 = sc0 >= thr, sc1 >= thr
            s0 = el0 & (~el1 | (sc0 >= sc1))
            snd = [s0, el1 & ~s0]
        can = eff_budget(lft, credit) >= 1
        snd = [snd[0] & can, snd[1] & can]
        U = rng.random((nU, 2, R, 1, M), dtype=np.float32)
        Uo = rng_obs.random((2, R, 1, M), dtype=np.float32)
        for c in range(2):
            ox, oy = px[c], py[c]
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
            hv_ = vals[None, None, None, :]
            if c == 0:
                gx, gy = P5._greedy_to(ox[..., None], oy[..., None], hv_, w[0][..., None])
            else:
                gx, gy = P5._greedy_to(ox[..., None], oy[..., None], w[1][..., None], hv_)
            match = ((gx == nx[..., None]) & (gy == ny[..., None])).astype(np.float32)
            if eps > 0:
                nact = np.zeros(shp, np.float32)
                for a_ in range(5):
                    nact += ((np.clip(ox + ACT[a_, 0], 0, DIM - 1) == nx)
                             & (np.clip(oy + ACT[a_, 1], 0, DIM - 1) == ny))
                match = (1 - eps) * match + eps * (nact / 5.0)[..., None]
            onc = vals[None, None, None, :] == cval[c][..., None]
            lf = (match * onc).sum(-1)
            ls = (match * ~onc).sum(-1) / (DIM - 1)
            for qq in qs:
                _q_move(qq[c], lf, ls)
        if proxy == "move":
            total += ((px[0] == cval[0]) & (py[0] == w[0])).astype(np.int16)
            total += (px[1] == w[1]) & (py[1] == cval[1])
        else:
            total += (~stale[0]).astype(np.int16) + ~stale[1]
        if j == L - 1:
            break
        if has_probe and j == 0:                               # probe outcomes of slot t (per particle)
            cond = [None, None]
            for c in range(2):
                if not root_p[c].any():
                    continue
                Fc = F[c]
                dec = Up[0, :, c][:, None, :] >= np.where(Fc > 0, e1, e0)
                det = ~dec & (Up[1, :, c][:, None, :] < np.where(Fc > 0, dB, dG))
                Rb = np.broadcast_to(Rp[:, c][:, None, :], shp)
                rep = (dec | det) & (Up[2, :, c][:, None, :] >= np.where(Rb, e1, e0))
                if kind == "K":                                # state-independent arrival (see k_leg_prob)
                    rep = np.broadcast_to(Up[0, :, c][:, None, :] < pk2, shp)
                o = np.where(dec & rep, O_G, np.where(det & rep, O_B, O_N))
                cond[c] = (np.broadcast_to(root_p[c], shp), o, rep)
            if delay == 2:
                q_sh = [[[x.copy() for x in qf] for qf in qc] for qc in q]
                tgt = q_sh
            else:
                tgt = q
            for c in range(2):
                if cond[c] is None:
                    continue
                pm, o, rep = cond[c]
                if link:
                    for f in range(2):
                        lk = Po[np.arange(R)[:, None, None], c, o, f]
                        lk = np.where(pm, lk, np.float32(1.0))
                        tgt[c][f][0] = tgt[c][f][0] * lk
                        tgt[c][f][1] = tgt[c][f][1] * lk
                if know:
                    rv = pm & rep
                    for f in range(2):
                        tgt[c][f][0] = np.where(rv & stale[c], 0, tgt[c][f][0])
                        tgt[c][f][1] = np.where(rv & ~stale[c], 0, tgt[c][f][1])
                nq = [[x.copy() for x in qf] for qf in tgt[c]]          # renormalise probe rows only (send roots
                _qnorm(nq)                                               # stay bit-identical to rollout5)
                for f in range(2):
                    for s_ in range(2):
                        tgt[c][f][s_] = np.where(pm, nq[f][s_], tgt[c][f][s_])
            qs = [q] + ([q_sh] if q_sh is not None else [])
        for c in range(2):
            sc_ = snd[c]
            dv = sc_ & (U[0, c] >= np.where(F[c] > 0, e1, e0))
            held[c] = np.where(dv, cval[c], held[c])
            stale[c] = stale[c] & ~dv
            rc = Uo[c] < psi[:, c][:, None, None]
            for qq in qs:
                _q_deliver(qq[c], sc_, e0, e1)
                _q_receipt(qq[c], rc, stale[c])
                _q_tm(qq[c], TM)
            F[c] = (U[1, c] < np.where(F[c] > 0, TM[1, 1], TM[0, 1])).astype(np.int8)
            nw = (U[3, c] * (DIM - 1)).astype(np.int8)
            sw_w = U[2, c] < ho[c]
            w[c] = np.where(sw_w, nw + (nw >= w[c]), w[c]).astype(np.int8)
            swc = U[4, c] < hz[c]
            nc = (U[5, c] * (DIM - 1)).astype(np.int8)
            cval[c] = np.where(swc, nc + (nc >= cval[c]), cval[c]).astype(np.int8)
            stale[c] = stale[c] | swc
            for qq in qs:
                _q_switch(qq[c], swc)
        lft = lft - (snd[0] | snd[1])
        if has_probe and j == 0:
            lft = lft - kp * (r_code >= 3)[:, :, None]
    return total.mean(2)


# ------------------------------------------------------------------ EVSI helpers
def _outcome_terms(kind, Pout, stale_mask, pk2=None):
    """Coarsened outcome events for the myopic VoI of a probe on one channel: list of (p_lik (2F, 2R) or None,
    p_vmask (n, V) or None, c_lik, c_vmask): probability factors and conditioning factors. Content is coarsened to
    the stale bit (v < c vs v >= c); w is not used (garbling: VoI of the coarse signal <= VoI of the full one)."""
    terms = []
    Prep = Pout[O_G] + Pout[O_B]
    fresh = ~stale_mask
    if kind == "L":
        for o in (O_N, O_G, O_B):
            if Pout[o].max() > 0:
                terms.append((Pout[o], None, Pout[o], None))
    elif kind == "K":
        Pa = np.full((2, 2), pk2)                            # state-independent arrival
        terms.append((1.0 - Pa, None, None, None))
        for m in (stale_mask, fresh):
            terms.append((Pa, m, None, m))
    else:
        terms.append((Pout[O_N], None, Pout[O_N], None))
        for o in (O_G, O_B):
            if Pout[o].max() > 0:
                for m in (stale_mask, fresh):
                    terms.append((Pout[o], m, Pout[o], m))
    return terms


def _apply(b6k, lik, vmask):
    """b6k (n, 2F, 2R, V, W) times factors."""
    x = b6k
    if lik is not None:
        x = x * lik[None, :, :, None, None]
    if vmask is not None:
        x = x * vmask[:, None, None, :, None]
    return x


# ------------------------------------------------------------------ simulator
def simulate6(data, param, K=4, policy="never", sense=None, probe=None, record=True, timing=None,
              roll_stream_obs=500_000, probe_stream=700_000, pu=None, record_voi=False):
    """C0c (pref5 ROLL1, imag 'obs', hazard w, filter w) plus PROBE. policy in POLICIES; sense = policy parameters
    (periodic: dict(P); ut: dict(var 'F'|'v', lo, hi, cd=2): trigger
    only if channel k was not probed in the last cd slots); probe = PROBE_DEFAULT overrides; pu = (Ud, Ur) override."""
    pc = dict(PROBE_DEFAULT)
    pc.update(probe or {})
    sense = sense or {}
    kind, kp, kr, dB, dG, delay = pc["kind"], float(pc["kp"]), float(pc["kr"]), pc["dB"], pc["dG"], int(pc["delay"])
    budget = pc.get("budget", "strict")
    assert budget in ("strict", "credit", "dither")
    credit = budget == "credit"
    assert policy in POLICIES and kind in KINDS and delay in (1, 2)
    E, V, eps = data["E"], data["V"], data["eps"]
    gv, sw, okc, badc = data["gv"], data["sw"], data["ok_ch"], data["bad_ch"]
    hz = data["hz"]
    ei = np.arange(E)[:, None, None]
    ai = np.arange(N)[None, :, None]
    pos = data["pos0"].copy()
    hv = np.zeros((E, N, 2), np.int64)
    c = np.zeros((E, N, 2), np.int64)
    left = np.full((E, N), float(K))
    if budget == "dither":
        left = left + budget_offsets(data["seeds"])
    left0 = left.copy()
    rew = np.zeros((E, T))
    sends = np.zeros((E, N), np.int64)
    probes = np.zeros((E, N), np.int64)
    paid_r = np.zeros((E, N))                    # responder budget paid (per agent)
    outc = np.zeros((E, 3), np.int64)
    receipts = np.zeros((E, N, 2), np.int64)
    stale = np.zeros(E)
    sent_prev = np.zeros((E, N, 2), bool)
    c_prev = np.zeros((E, N, 2), np.int64)
    rec_arr = np.zeros((E, N, 2), bool)
    rec_val = np.zeros((E, N, 2), np.int64)
    prev_pos = pos.copy()
    vr = np.arange(V)
    gvr = gv[:, R_IDX, K_IDX]
    t_start = time.perf_counter()
    t_roll, n_roll = 0.0, 0
    regime = data["regime"]
    W = DIM
    e_l, TM, _ = link_model(regime)
    dS = 1 - e_l
    fl = P5.Filter(E, V, regime, hz, eps, W)
    f6 = Filter6(E, V, regime, hz, eps, W)
    Pout = outcome_probs(e_l, dB, dG)
    pk = k_leg_prob(e_l, TM)
    Ud, Ur = pu if pu is not None else probe_uniforms(data["seeds"])
    informed = np.zeros((E, N, 2), bool)
    last_probe = np.full((E, N, 2), -10 ** 6)
    pending = None                               # (rows (E, N, 2), lik (n, 2, 2, V, W)) from the previous slot
    send_log = np.zeros((E, N, 2, T), bool) if record else None
    probe_log = np.zeros((E, N, 2, T), bool) if record else None
    stale_log = np.zeros((E, N, 2, T), bool) if record else None
    left_log = np.zeros((E, N, T)) if record else None
    voi_log = [] if record_voi else None
    M = param.get("M", 128)
    for t in range(T):
        if t >= 1:
            c = c + sw[:, :, :, t]
        c_ch = c[:, R_IDX, K_IDX]
        hv_ch = hv[:, R_IDX, K_IDX]
        wt = P5.w_true(gv, hv)
        if t >= 1:
            fl.observe(rec_arr, rec_val, prev_pos, pos, gvr)
            rows, lik = pending if pending is not None else (None, None)
            informed |= f6.observe(rec_arr, rec_val, prev_pos, pos, gvr, rows, lik, delay)
            pending = None
            fl.predict(sent_prev, c_prev)
            f6.predict(sent_prev, c_prev)
        if record:
            left_log[..., t] = left
        # ---------------- decision
        b = fl.b if not informed.any() else np.where(informed[..., None, None, None], f6.marginal(), fl.b)
        bv = b.sum(5)
        stl = (vr < c_ch[..., None])[:, :, :, None, :]
        S = np.round((bv * stl * dS[:, None]).sum((3, 4)), 12)
        best_all = np.zeros((E, N), np.int64)        # 0 skip, 1/2 send channel 0/1, 3/4 probe channel 0/1
        leff = eff_budget(left, credit)                  # integer sends still possible (= left without probes)
        guard = eff_budget(left - kp, credit) >= 1       # a probe must leave at least one send
        act_rows = (leff >= 1) & (S > 0).any(-1)
        if act_rows.any():
            tr0 = time.perf_counter()
            re, ra_ = np.nonzero(act_rows)
            Sa = S[re, ra_] > 0
            both = Sa.all(1)
            best = np.zeros(len(re), np.int64)
            posc = pos[:, R_IDX]
            gk_all = np.where(vr <= c_ch[..., None], gvr, -1)
            for g, sel in enumerate((both, ~both)):
                ii_all = np.nonzero(sel)[0]
                for bi, i0 in enumerate(range(0, len(ii_all), P4.ROLL_BATCH)):
                    ii = ii_all[i0:i0 + P4.ROLL_BATCH]
                    e_, a_ = re[ii], ra_[ii]
                    if g == 0:
                        roots = np.tile(np.array([0, 1, 2]), (len(ii), 1))
                    else:
                        roots = np.stack([np.zeros(len(ii), np.int64), np.where(Sa[ii, 0], 1, 2)], 1)
                    bel = b[e_, a_]
                    psi = (receipts[e_, a_] + 1.0) / (t + 2.0)
                    sub = 1000 * g + bi

                    def rng_main():
                        return P4.rollout_rng(data["seeds"], t, sub)

                    def rng_o():
                        return P4.rollout_rng(data["seeds"], t, roll_stream_obs + sub)
                    common = (gk_all[e_, a_], c_ch[e_, a_], posc[e_, a_])
                    if policy == "roll" and guard[e_, a_].any():
                        rts = np.concatenate([roots, np.tile(np.array([3, 4]), (len(ii), 1))], 1)
                        Q = rollout6(bel, f6.b[e_, a_], *common, left[e_, a_], t, hz, e_l, TM, eps, param["base"], K,
                                     rts, rng_main(), M=M, proxy=param.get("proxy", "move"), psi=psi,
                                     rng_obs=rng_o(), rng_probe=P4.rollout_rng(data["seeds"], t, probe_stream + sub),
                                     kind=kind, kp=kp, dB=dB, dG=dG, delay=delay, credit=credit)
                        Q = np.round(Q, 9)
                        Q[~guard[e_, a_], roots.shape[1]:] = -np.inf
                        best[ii] = rts[np.arange(len(ii)), np.argmax(Q, 1)]
                    else:
                        Q = P5.rollout5(bel, *common, leff[e_, a_], t, hz, e_l, TM, eps, param["base"], K, roots,
                                        rng_main(), M=M, steps=1, proxy=param.get("proxy", "move"), imag="obs",
                                        psi=psi, rng_obs=rng_o())
                        Q = np.round(Q, 9)
                        best[ii] = roots[np.arange(len(ii)), np.argmax(Q, 1)]
                        gd = guard[e_, a_]
                        if policy == "evsi" and gd.any():
                            jj = np.nonzero(gd)[0]                   # VoI only where a probe is allowed
                            ej, aj = e_[jj], a_[jj]
                            b6 = f6.b[ej, aj]
                            bm = b6.sum(3)
                            cj = (gk_all[ej, aj], c_ch[ej, aj], posc[ej, aj])
                            rj, pj, lj = roots[jj], psi[jj], leff[ej, aj]

                            def Qof(belx, lx):
                                return np.round(P5.rollout5(belx, *cj, lx, t, hz, e_l, TM, eps, param["base"], K,
                                                            rj, rng_main(), M=M, steps=1,
                                                            proxy=param.get("proxy", "move"), imag="obs", psi=pj,
                                                            rng_obs=rng_o()), 9)
                            Vref = Qof(bm, lj).max(1)
                            lam = Vref - Qof(bm, lj - 1.0).max(1) if kp + kr > 0 else np.zeros(len(jj))
                            opp = Q[jj].max(1) - Q[jj, 0]
                            voi = np.zeros((len(jj), 2))
                            for k in range(2):
                                stm_k = vr[None, :] < c_ch[ej, aj][:, k][:, None]
                                acc = np.zeros(len(jj))
                                for pl, pv, cl, cv in _outcome_terms(kind, Pout, stm_k, pk * pk):
                                    po = _apply(b6[:, k], pl, pv).sum((1, 2, 3, 4))
                                    if (cl is None and cv is None) or po.max() <= 1e-12:
                                        acc += po * Vref
                                        continue
                                    bk = _apply(b6[:, k], cl, cv)
                                    z = bk.sum((1, 2, 3, 4), keepdims=True)
                                    okz = z[:, 0, 0, 0, 0] > 1e-12
                                    b6o = b6.copy()
                                    b6o[:, k] = np.where(z > 1e-12, bk / np.where(z > 1e-12, z, 1.0), b6[:, k])
                                    Qo = Qof(b6o.sum(3), lj).max(1)
                                    acc += np.where(okz, po * Qo, po * Vref)
                                voi[:, k] = acc - Vref
                            kb = np.argmax(voi, 1)
                            gain = voi[np.arange(len(jj)), kb] - opp - (kp + kr) * lam
                            if voi_log is not None:
                                voi_log.append(np.concatenate([voi, gain[:, None], opp[:, None], lam[:, None]], 1))
                            best[ii[jj]] = np.where(gain > 1e-9, 3 + kb, best[ii[jj]])
            best_all[re, ra_] = best
            t_roll += time.perf_counter() - tr0
            n_roll += len(re)
        if policy == "periodic":
            P = int(sense.get("P", 4))
            if t >= 1 and t % P == 0:
                kk = (t // P) % 2
                best_all = np.where(guard, 3 + kk, best_all)
        elif policy == "ut":
            var, lo, hi = sense.get("var", "F"), float(sense.get("lo", 0.1)), float(sense.get("hi", 0.8))
            cd = int(sense.get("cd", 2))                                    # cooldown: no re-trigger within cd slots
            ks = np.clip(best_all - 1, 0, 1)
            sending = (best_all == 1) | (best_all == 2)
            if var == "F":
                qv = b.sum((4, 5))[..., 1]                                 # P(F = B) per channel
            else:
                qv = (bv * ~stl).sum((3, 4))                               # P(receiver already holds current)
            qk = np.take_along_axis(qv, ks[..., None], -1)[..., 0]
            lpk = np.take_along_axis(last_probe, ks[..., None], -1)[..., 0]
            trig = sending & guard & (qk >= lo) & (qk <= hi) & (t - lpk > cd)
            best_all = np.where(trig, 3 + ks, best_all)
        best_all = np.where((best_all >= 3) & ~guard, 0, best_all)
        send = np.zeros((E, N, 2), bool)
        prb = np.zeros((E, N, 2), bool)
        for kk in range(2):
            send[..., kk] = best_all == kk + 1
            prb[..., kk] = best_all == kk + 3
        do = send.any(-1)
        dop = prb.any(-1)
        last_probe = np.where(prb, t, last_probe)
        left -= do
        left -= kp * dop
        sends += do
        probes += dop
        if send_log is not None:
            send_log[..., t] = send
            probe_log[..., t] = prb
        # ---------------- probe outcomes (slot t), applied at the next observe
        if prb.any():
            dec = okc[:, :, :, t]
            badt = badc[:, :, :, t]
            Rb = badc[:, P_A, P_K, t]
            o_all = np.full((E, N, 2), O_N)
            for a in range(N):
                for k in range(2):
                    m = prb[:, a, k]
                    if not m.any():
                        continue
                    r = R_IDX[a, k]
                    canr = left[:, r] >= kr - 1e-12
                    if kind == "K":
                        o, att = probe_outcome_k(Ud[:, a, k, t], Ur[:, a, k, t], pk, canr)
                    else:
                        o, att = probe_outcome(dec[:, a, k], badt[:, a, k], Rb[:, a, k], Ud[:, a, k, t],
                                               Ur[:, a, k, t], e_l, dB, dG, canr)
                    pay = m & att
                    left[:, r] -= kr * pay
                    paid_r[:, r] += kr * pay
                    o_all[:, a, k] = np.where(m, o, O_N)
            for o in range(3):
                outc[:, o] += ((o_all == o) & prb).sum((1, 2))
            lik = probe_likelihood(o_all[prb], kind, Pout, hv_ch[prb], wt[prb], V, W)
            pending = (prb.copy(), lik)
        hb = hv
        tgt = np.stack([gv[ei[..., 0], ai[..., 0], 0, hb[..., 0]], gv[ei[..., 0], ai[..., 0], 1, hb[..., 1]]], -1)
        cur = np.stack([gv[ei[..., 0], ai[..., 0], 0, c[..., 0]], gv[ei[..., 0], ai[..., 0], 1, c[..., 1]]], -1)
        prev_pos = pos
        nxt = P4.greedy(pos, tgt)
        if eps > 0:
            rnd = np.clip(pos + ACT[data["na"][:, :, t]], 0, DIM - 1)
            nxt = np.where((data["nu"][:, :, t] < eps)[..., None], rnd, nxt)
        pos = nxt
        rew[:, t] = (pos == cur).all(-1).mean(1)
        stale += (hb < c).any(-1).mean(1)
        if record:
            stale_log[..., t] = hb < c
        okt = okc[:, :, :, t]
        deliv = send & okt
        rec_arr = deliv[:, P_A, P_K]
        rec_val = hv_ch
        receipts += rec_arr
        newv = np.where(deliv, c_ch, -1)
        upd = np.full((E, N, 2), -1)
        for a in range(N):
            for k in range(2):
                upd[:, R_IDX[a, k], k] = newv[:, a, k]
        hv = np.maximum(hv, upd)
        sent_prev, c_prev = send, c_ch.copy()
    out = dict(J=rew.mean(1), sends=sends.mean(1), stale=stale / T, receipts=receipts.mean((1, 2)),
               probes=probes.mean(1), probes_agent=probes, sends_agent=sends, paid_r=paid_r, left_final=left,
               out_N=outc[:, O_N], out_G=outc[:, O_G], out_B=outc[:, O_B],
               probe_budget=(kp * probes.sum(1) + paid_r.sum(1)) / N, left0=left0)
    if record:
        out.update(P4.fact_stats(send_log, stale_log, left_log))
        out["send_log"] = send_log
        out["probe_log"] = probe_log
    if voi_log is not None:
        out["voi"] = np.concatenate(voi_log) if voi_log else np.zeros((0, 5))      # voi0, voi1, gain, opp, lam
    if timing is not None:
        timing["wall_s"] = timing.get("wall_s", 0.0) + time.perf_counter() - t_start
        timing["roll_s"] = timing.get("roll_s", 0.0) + t_roll
        timing["n_roll"] = timing.get("n_roll", 0) + n_roll
        timing["n_dec"] = timing.get("n_dec", 0) + E * N * T
    return out


def run_chunked6(data, param, K, chunk=1000, **kw):
    E = data["E"]
    pu = kw.pop("pu", None) or probe_uniforms(data["seeds"])
    outs = []
    for i in range(0, E, chunk):
        sl = slice(i, i + chunk)
        outs.append(simulate6(P4.slice_data(data, sl), param, K, pu=(pu[0][sl], pu[1][sl]), **kw))
    res = {}
    for k in outs[0]:
        res[k] = np.concatenate([o[k] for o in outs])
    return res


# ------------------------------------------------------------------ reduced exact DP (PRef-mini + PROBE)
def _mini_probe_terms(m, pr, b):
    """Probe outcome branches on the mini belief b (8 states (F, s1, s2)): list of (prob, conditioned belief)."""
    kind, e_rev, dB, dG = pr["kind"], pr["e_rev"], pr["dB"], pr.get("dG", 0.0)
    e = m["e"]
    link, know = KINDS[kind]
    pG = [(1 - e[f]) * (1 - e_rev) for f in range(2)]
    pB = [e[f] * (dB if f == 1 else dG) * (1 - e_rev) for f in range(2)]
    pN = [1 - pG[f] - pB[f] for f in range(2)]
    out = []

    def add(lik_p, lik_c):
        p = sum(b[i] * lik_p(i) for i in range(8))
        if p <= 0:
            return
        cb = [b[i] * lik_c(i) for i in range(8)]
        z = sum(cb)
        out.append((p, [x / z for x in cb] if z > 0 else list(b)))
    F_ = [PM.STATES[i][0] for i in range(8)]
    S_ = [PM.STATES[i][1:] for i in range(8)]
    if kind == "L":
        for pv in (pN, pG, pB):
            add(lambda i, pv=pv: pv[F_[i]], lambda i, pv=pv: pv[F_[i]])
    elif kind == "K":                                        # state-independent arrival (see k_leg_prob)
        pa = sum(m["pi"][f] * (1 - e[f]) for f in range(2)) * (1 - e_rev)
        add(lambda i: 1 - pa, lambda i: 1.0)
        for s in itertools.product(range(2), range(2)):
            add(lambda i, s=s: pa * (S_[i] == s), lambda i, s=s: float(S_[i] == s))
    else:
        add(lambda i: pN[F_[i]], lambda i: pN[F_[i]])
        for pv in (pG, pB):
            for s in itertools.product(range(2), range(2)):
                add(lambda i, pv=pv, s=s: pv[F_[i]] * (S_[i] == s), lambda i, pv=pv, s=s: pv[F_[i]] * (S_[i] == s))
    return out


def mini_step(m, b, a, pr):
    """PRef-mini outcomes after action a (0 skip, 1 / 2 send fact, 3 probe) at decision belief b: list of
    (prob, next belief key, expected reward). Receipt and probe outcomes both concern s(t) / F_t and are applied
    before the delivery (none for a probe), the GE transition and the observed switches (delay 1)."""
    rho, (h1, h2), TM, e = m["rho"], m["h"], m["TM"], m["e"]
    out = {}
    rec = [(1 - rho, None)] if rho < 1 else []
    if rho > 0:
        for s1, s2 in itertools.product(range(2), range(2)):
            p = sum(b[f * 4 + s1 * 2 + s2] for f in range(2))
            if p > 0:
                rec.append((rho * p, (s1, s2)))
    for pr_r, r in rec:
        bb = list(b)
        if r is not None:
            bb = [x if (PM.STATES[i][1], PM.STATES[i][2]) == r else 0.0 for i, x in enumerate(bb)]
            z = sum(bb)
            bb = [x / z for x in bb]
        branches = [(1.0, bb)] if a != 3 else _mini_probe_terms(m, pr, bb)
        for pp, bq in branches:
            nb = [0.0] * 8
            for i, x in enumerate(bq):
                if x == 0:
                    continue
                f, s1, s2 = PM.STATES[i]
                if a in (0, 3):
                    nb[i] += x
                else:
                    pd = 1 - e[f]
                    s_new = (0, s2) if a == 1 else (s1, 0)
                    nb[f * 4 + s_new[0] * 2 + s_new[1]] += x * pd
                    nb[i] += x * (1 - pd)
            tb = [0.0] * 8
            for i, x in enumerate(nb):
                if x == 0:
                    continue
                f, s1, s2 = PM.STATES[i]
                for g in range(2):
                    tb[g * 4 + s1 * 2 + s2] += x * TM[f][g]
            for w1, w2 in itertools.product(range(2), range(2)):
                ps = (h1 if w1 else 1 - h1) * (h2 if w2 else 1 - h2)
                if ps == 0:
                    continue
                sb = [0.0] * 8
                for i, x in enumerate(tb):
                    if x == 0:
                        continue
                    f, s1, s2 = PM.STATES[i]
                    sb[f * 4 + (1 if w1 else s1) * 2 + (1 if w2 else s2)] += x
                rw = sum(x * ((1 - PM.STATES[i][1]) + (1 - PM.STATES[i][2])) for i, x in enumerate(sb))
                kb = PM.key(sb)
                p = pr_r * pp * ps
                if p <= 0:
                    continue
                if kb in out:
                    out[kb][0] += p
                else:
                    out[kb] = [p, rw]
    return [(p, kb, rw) for kb, (p, rw) in out.items()]


class MiniSolver6:
    """Exact finite-horizon DP on PRef-mini with PROBE (cost kp; budget kept to 1e-9). allow_probe False = the
    no-probe problem (equals pref_mini OPT). Ties prefer SKIP, then sends, then PROBE (max takes the first)."""

    def __init__(self, m, pr, kp, allow_probe=True, credit=False, u=0.0):
        self.m, self.pr, self.kp, self.allow, self.credit = m, pr, float(kp), allow_probe, credit
        self.left0 = round(float(m["K"]) + u, 9)              # u: dithered budget offset (strict rule)
        self.cache = {}

    def outcomes(self, b, a):
        k = (b, a)
        if k not in self.cache:
            self.cache[k] = mini_step(self.m, b, a, self.pr)
        return self.cache[k]

    def actions(self, left):
        acts = [0]
        if (left > 1e-9) if self.credit else (left >= 1 - 1e-9):
            acts += [1, 2]
        if self.allow and left >= self.kp - 1e-12:
            acts.append(3)
        return acts

    def cost(self, a):
        return 1.0 if a in (1, 2) else (self.kp if a == 3 else 0.0)

    def q(self, t, left, b, a, vfun):
        nl = round(left - self.cost(a), 9)
        return sum(p * (rw + (vfun(t + 1, nl, nb) if t + 1 < self.m["T"] else 0.0)) for p, nb, rw in
                   self.outcomes(b, a))

    def opt(self):
        @functools.lru_cache(maxsize=None)
        def V(t, left, b):
            return max(self.q(t, left, b, a, V) for a in self.actions(left))
        self.V = V
        return V(0, self.left0, PM.init_belief(self.m))

    def best_action(self, t, left, b):
        qs = [(self.q(t, left, b, a, self.V), a) for a in self.actions(left)]
        top = max(x[0] for x in qs)
        return next(a for qv, a in qs if qv >= top - 1e-12)

    def evaluate(self, policy):
        @functools.lru_cache(maxsize=None)
        def V(t, left, b):
            a = policy(t, left, b)
            if a not in self.actions(left):
                a = 0
            return self.q(t, left, b, a, V)
        return V(0, self.left0, PM.init_belief(self.m))


def mini_policies_dither(m, pr, kp, n_u=8):
    """Dithered budget on PRef-mini: mean over u = (i + 0.5) / n_u of the strict-rule values with budget K + u."""
    rs = [mini_policies(m, pr, kp, u=(i + 0.5) / n_u) for i in range(n_u)]
    return {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}


def mini_policies(m, pr, kp, credit=False, u=0.0):
    """Exact values on PRef-mini: OPT-noprobe (= never), OPT with probe, and never / periodic(P) / ut-F / evsi rules
    on top of the no-probe optimal send policy. Returns dict name -> value."""
    s0 = MiniSolver6(m, pr, kp, allow_probe=False, credit=credit, u=u)
    v0 = s0.opt()
    s1 = MiniSolver6(m, pr, kp, allow_probe=True, credit=credit, u=u)
    ok = lambda l: eff_budget(l - kp, credit) >= 1                         # noqa: E731  probe guard
    v1 = s1.opt()
    V0 = s0.V

    def base(t, left, b):
        return s0.best_action(t, left, b)

    def q0(t, left, b, a):
        return s0.q(t, left, b, a, V0)

    res = {"OPT_noprobe": v0, "OPT_probe": v1}
    for P in (2, 3, 5):
        res[f"periodic{P}"] = s1.evaluate(lambda t, l, b, P=P: 3 if (t >= 1 and t % P == 0 and ok(l))
                                          else base(t, l, b))
    pB = lambda b: sum(b[4:])                                               # noqa: E731

    def ut(t, l, b, lo=0.1, hi=0.8):
        a = base(t, l, b)
        return 3 if (a in (1, 2) and lo <= pB(b) <= hi and ok(l)) else a
    res["ut_F"] = s1.evaluate(ut)

    def evsi(t, l, b):
        a = base(t, l, b)
        if not ok(l):
            return a
        acts = s0.actions(l)
        qb = [q0(t, l, b, x) for x in acts]
        vref = max(qb)
        voi = -vref
        for p, cb in _mini_probe_terms(m, pr, list(b)):
            kb = PM.key(cb)
            voi += p * max(q0(t, l, kb, x) for x in acts)
        l1 = round(l - 1, 9)
        lam = vref - max(q0(t, l1, b, x) for x in s0.actions(l1))           # shadow price of one send
        opp = vref - qb[0]
        return 3 if voi - opp - kp * lam > 1e-12 else a
    res["evsi"] = s1.evaluate(evsi)
    return res
