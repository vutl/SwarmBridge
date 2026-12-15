"""A-D: teammate-held information transition in PRef (pre-registration
reports/phases/2026-12-15_cisdm/pref-transition-prereg.md). pref4 is imported and left unchanged.

What is modelled. Channel (a, k): sender a carries component k of receiver R = R_IDX[a, k]; w = R's held value of its
OTHER component (delivered by another sender). The receiver moves toward (held_k, w). pref4 (C0) lets w switch with the
other component's hazard h_{1-k}. Here a transition model gives rho = P(w_{t+1} != w_t | causal features) instead; the
destination stays uniform over the other W - 1 values.

Pieces:
- `Filter`: the RF+B filter of pref4 (same operations, same order; default path bit-identical), with optional rho model
  in the w prediction step, and causal feature tracking (MAP-w changes etc.).
- feature vector FEAT_W per channel at the prediction point of step t (after the receipt and move updates of t, before
  the w prediction): see `features`. A hazard-model shadow filter supplies the history features whenever the acting
  arm has no W = 7 filter or uses a non-hazard rho (so features mean the same thing in data and in planning).
- rho models: `Hazard` (C0), `M1` (Beta-smoothed hierarchical count table over (h_f, h_o, K, regime, eps, t-bin, n_hat)),
  `M2` (numpy forward of an MLP trained in pref5_fit.py). Each gives rho for filter rows and a (rows, 2, T + 2, NMAX + 1)
  grid over (time index, n_hat) for rollouts (other history features frozen at the decision).
- `rollout5`: pref4.rollout_q plus (i) rho grids for the w switch (same uniforms -> CRN with C0), path count of w changes,
  (ii) imag 'obs': the continuation belief q(F, stale) per particle is updated from the particle's sampled receiver move
  and sampled receipts (separate random stream) instead of open-loop.
- `simulate5`: pref4.simulate plus rho models, wmode 'filter' | 'true' (true current w given to the rollout; privileged,
  current only) | 'priv' (true current F, held version and w; privileged) | 'p<subset of Fvw>' (privileged subset,
  PRIV_COMPS), imag 'open' | 'obs', record_w (transition
  data), eval_models (extra filters for transition metrics).
"""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pref4 as P4  # noqa: E402
from channel import REGIMES  # noqa: E402
from pref import link_model  # noqa: E402

DIM, N, T = P4.DIM, P4.N, P4.T
R_IDX, K_IDX, P_A, P_K, ACT = P4.R_IDX, P4.K_IDX, P4.P_A, P4.P_K, P4.ACT
NMAX = 8
# privileged current-state access (16/12 decomposition): wmode -> components given exactly at the decision
# (F = current channel states, v = receiver-held version, w = receiver-held other component)
PRIV_COMPS = {"true": "w", "priv": "Fvw", "pF": "F", "pv": "v", "pw": "w", "pFv": "Fv", "pFw": "Fw", "pvw": "vw",
              "pFvw": "Fvw"}
FEAT_W = ["t", "nhat", "since_chg", "stat", "left_frac", "psi", "K", "h_f", "h_o", "pdel", "is_ge", "lburst", "eps"]
N_HIST = 4          # since_chg, stat, left_frac, psi: frozen inside rollouts


def regime_feats(regime):
    reg = REGIMES[regime]
    e, TM, pi = link_model(regime)
    pdel = float(1.0 - pi @ e)
    is_ge = float(reg.kind == "ge")
    lburst = float(math.log2(1.0 + reg.burst)) if reg.kind == "ge" else 0.0
    return pdel, is_ge, lburst


def static_feats(K, hz, regime, eps):
    """(2, 7) per component k: K, h_f, h_o, pdel, is_ge, lburst, eps."""
    pdel, is_ge, lburst = regime_feats(regime)
    return np.array([[K, hz[k], hz[1 - k], pdel, is_ge, lburst, eps] for k in range(2)], float)


# ------------------------------------------------------------------ rho models
class Hazard:
    name = "C0"

    def rho(self, X):
        return X[:, 8].copy()                                     # h_o

    def grid(self, ctx, t0):
        return None


class M1:
    """Beta-smoothed hierarchical count table. Levels: L0 (h_o, K, eps, t-bin, n) with prior h_o * pdel; L1 adds
    (is_ge, h_f); L2 adds (lburst, pdel). rho_L = (n1 + alpha rho_parent) / (n + alpha)."""
    name = "M1"

    def __init__(self, alpha=20.0, tbin=5):
        self.alpha, self.tbin = alpha, tbin
        self.tabs = [dict(), dict(), dict()]

    @staticmethod
    def _keys(X, tbin):
        t = np.floor(X[:, 0] / tbin)
        n = np.minimum(X[:, 1], NMAX)
        k0 = np.stack([np.round(X[:, 8], 5), X[:, 6], np.round(X[:, 12], 3), t, n], 1)
        k1 = np.concatenate([k0, np.stack([X[:, 10], np.round(X[:, 7], 5)], 1)], 1)
        k2 = np.concatenate([k1, np.stack([np.round(X[:, 11], 4), np.round(X[:, 9], 5)], 1)], 1)
        return [k0, k1, k2]

    def fit(self, X, y):
        y = np.asarray(y, float)
        for lev, K_ in enumerate(self._keys(X, self.tbin)):
            u, inv = np.unique(K_, axis=0, return_inverse=True)
            n = np.bincount(inv.ravel(), minlength=len(u))
            n1 = np.bincount(inv.ravel(), weights=y, minlength=len(u))
            self.tabs[lev] = {tuple(r): (a, b) for r, a, b in zip(u.tolist(), n1, n)}
        return self

    def rho(self, X):
        X = np.asarray(X, float)
        keys = self._keys(X, self.tbin)
        out = X[:, 8] * X[:, 9]                                    # root prior h_o * pdel
        for lev in range(3):
            u, inv = np.unique(keys[lev], axis=0, return_inverse=True)
            n1 = np.zeros(len(u))
            n = np.zeros(len(u))
            for i, r in enumerate(u.tolist()):
                v = self.tabs[lev].get(tuple(r))
                if v is not None:
                    n1[i], n[i] = v
            inv = inv.ravel()
            out = (n1[inv] + self.alpha * out) / (n[inv] + self.alpha)
        return out

    def grid(self, ctx, t0):
        """M1 ignores the history columns, so the grid depends on the static columns only (cached per call)."""
        R, _, Fd = ctx.shape
        flat = ctx.reshape(-1, Fd)
        u, first, inv = np.unique(flat[:, 6:], axis=0, return_index=True, return_inverse=True)
        gu = _grid_eval(self, flat[first][:, None, :].repeat(2, 1), t0)[:, 0]          # (nu, T + 2, NMAX + 1)
        return gu[inv.ravel()].reshape(R, 2, T + 2, NMAX + 1)

    def state(self):
        return dict(alpha=self.alpha, tbin=self.tbin,
                    tabs=[[list(k) + list(v) for k, v in tab.items()] for tab in self.tabs])

    @classmethod
    def from_state(cls, st):
        m = cls(st["alpha"], st["tbin"])
        for lev, rows in enumerate(st["tabs"]):
            m.tabs[lev] = {tuple(r[:-2]): (r[-2], r[-1]) for r in rows}
        return m


class M2:
    """MLP Bernoulli head (numpy forward). weights: list of (W, b); mu, sd input normalisation; SiLU hidden."""
    name = "M2"

    def __init__(self, weights, mu, sd):
        self.Ws = [(np.asarray(W, np.float32), np.asarray(b, np.float32)) for W, b in weights]
        self.mu, self.sd = np.asarray(mu, np.float32), np.asarray(sd, np.float32)

    def logit(self, X):
        h = (np.asarray(X, np.float32) - self.mu) / self.sd
        for i, (W, b) in enumerate(self.Ws):
            h = h @ W + b
            if i < len(self.Ws) - 1:
                h = h / (1.0 + np.exp(-h))
        return h[:, 0].astype(np.float64)

    def rho(self, X):
        z = np.clip(self.logit(X), -30, 30)
        return 1.0 / (1.0 + np.exp(-z))

    def grid(self, ctx, t0):
        return _grid_eval(self, ctx, t0)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        L = int(d["n_layers"])
        return cls([(d[f"W{i}"], d[f"b{i}"]) for i in range(L)], d["mu"], d["sd"])


def _grid_eval(model, ctx, t0):
    """ctx (R, 2, F) feature rows at the decision; returns (R, 2, T + 2, NMAX + 1) rho over time index >= t0 and
    n_hat (entries for time < t0 are unused and left at 0). Time and n_hat replace columns 0 and 1."""
    R = ctx.shape[0]
    ts = np.arange(t0, T + 2)
    ns = np.arange(NMAX + 1)
    X = np.broadcast_to(ctx[:, :, None, None, :], (R, 2, len(ts), len(ns), ctx.shape[-1])).copy()
    X[..., 0] = ts[None, None, :, None]
    X[..., 1] = ns[None, None, None, :]
    g = np.zeros((R, 2, T + 2, NMAX + 1))
    g[:, :, t0:] = model.rho(X.reshape(-1, ctx.shape[-1])).reshape(R, 2, len(ts), len(ns))
    return g


# ------------------------------------------------------------------ filter
class Filter:
    """RF+B filter b(F, v, w) per (episode, sender, channel), pref4 operations in pref4 order. rho_model None = the
    exact pref4 WT matrix path."""

    def __init__(self, E, V, regime, hz, eps, W, rho_model=None):
        self.e_l, self.TM, pi = link_model(regime)
        self.dS = 1 - self.e_l
        self.W, self.eps, self.hz = W, eps, np.asarray(hz, float)
        self.vr = np.arange(V)
        self.rho_model = rho_model
        self.b = np.zeros((E, N, 2, 2, V, W))
        self.b[..., 0, :] = pi[:, None] / W
        if W > 1:
            ho = self.hz[::-1]
            self.WT = np.stack([(1 - h) * np.eye(W) + (h / (W - 1)) * (1 - np.eye(W)) for h in ho])
        self.wmap = np.full((E, N, 2), -1)
        self.nchg = np.zeros((E, N, 2))
        self.since = np.zeros((E, N, 2))
        self.move_ll = None

    def observe(self, rec_arr, rec_val, prev_pos, pos, gvr, track_ll=False):
        b, vr = self.b, self.vr
        if rec_arr.any():
            b = b * np.where(rec_arr[..., None], vr == rec_val[..., None], True)[:, :, :, None, :, None]
        if self.W > 1:
            L = P4.move_lik_tab(prev_pos[:, R_IDX], pos[:, R_IDX], gvr, self.eps)[:, :, :, None, :, :]
            if track_ll:
                self.move_ll = np.log(np.maximum((b * L).sum((3, 4, 5)) / b.sum((3, 4, 5)), 1e-300))
            b = b * L
        self.b = b / b.sum((3, 4, 5), keepdims=True)
        if self.W > 1:                                                  # causal history features (MAP w)
            wm = self.b.sum((3, 4)).argmax(-1)
            ch = (wm != self.wmap) & (self.wmap >= 0)
            self.nchg = self.nchg + ch
            self.since = np.where(ch, 0.0, self.since + 1.0)
            self.wmap = wm

    def predict(self, sent_prev, c_prev, rho=None):
        b, vr, TM = self.b, self.vr, self.TM
        if sent_prev.any():
            d = self.dS[None, None, None, :, None, None]
            lt = ((vr < c_prev[..., None]) & sent_prev[..., None])[:, :, :, None, :, None]
            moved = (b * lt).sum(4) * d[..., 0, :]
            b = b - b * lt * d
            onehot = (vr == c_prev[..., None])[:, :, :, None, :, None]
            b = b + np.where(sent_prev[..., None, None, None], moved[:, :, :, :, None, :] * onehot, 0.0)
        b0, b1 = b[:, :, :, 0], b[:, :, :, 1]
        b = np.stack([b0 * TM[0, 0] + b1 * TM[1, 0], b0 * TM[0, 1] + b1 * TM[1, 1]], 3)
        if self.W > 1:
            if rho is None:
                b = np.stack([b[:, :, k] @ self.WT[k] for k in range(2)], 2)
            else:
                r = rho[:, :, :, None, None, None]
                tot = b.sum(-1, keepdims=True)
                b = (1 - r) * b + r / (self.W - 1) * (tot - b)
        self.b = b

    def condition(self, mask):
        self.b = self.b * mask
        self.b = self.b / self.b.sum((3, 4, 5), keepdims=True)


def features(t, filt, stat, left, K, receipts, stat_feats):
    """(E, N, 2, len(FEAT_W)) at the prediction point of step t (see module doc)."""
    E = left.shape[0]
    X = np.zeros((E, N, 2, len(FEAT_W)))
    X[..., 0] = t
    X[..., 1] = np.minimum(filt.nchg, NMAX)
    X[..., 2] = np.minimum(filt.since, T)
    X[..., 3] = stat
    X[..., 4] = (left / K)[..., None]
    X[..., 5] = (receipts + 1.0) / (t + 2.0)
    X[..., 6:] = stat_feats[None, None]
    return X


def w_true(gv, hv):
    """(E, N, 2): true held value of the other component of channel (a, k)'s receiver."""
    E = gv.shape[0]
    ei = np.arange(E)[:, None, None]
    return gv[ei, R_IDX[None], (1 - K_IDX)[None], hv[ei, R_IDX[None], (1 - K_IDX)[None]]]


# ------------------------------------------------------------------ rollout
def rollout5(bel, gvk, cver, posr, left, t, hz, e_l, TM, eps, base, K, roots, rng, M=128, steps=1, proxy="move",
             rgrid=None, nhat0=None, imag="open", psi=None, rng_obs=None):
    """pref4.rollout_q with (i) rho grids rgrid (R, 2, T + 2, NMAX + 1) for the w switch (None = hazard h_{1-k}; same
    uniform U[2] either way, so CRN holds), w-change path counts added to nhat0 (R, 2); (ii) imag 'obs': observation-aware
    continuation belief q(F, stale) per particle, updated from the particle's own sampled receiver move (likelihood of
    'fresh' = target (current value, w) vs 'stale' = mean over other values) and from sampled receipts (prob psi (R, 2),
    separate stream rng_obs) that reveal the particle's stale bit; never from the realised future."""
    R, _, _, V, _ = bel.shape
    hz = np.asarray(hz, float)
    ho = hz[::-1]
    Fp, vp, wp = P4.sample_particles(bel, M, rng)
    heldp = np.take_along_axis(gvk, vp, -1)
    cvalp = np.take_along_axis(gvk, cver[..., None], -1)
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
    bv = bel.sum(-1)
    stm = (np.arange(V) < cver[..., None])[:, :, None, :]
    pF = np.zeros((R, 2, T - t + 1, 2))
    pF[:, :, 0] = bv.sum(-1)
    for n in range(1, T - t + 1):
        pF[:, :, n] = pF[:, :, n - 1] @ TM
    pF = pF.astype(np.float32)
    st1 = (bv * stm).sum(-1)
    bs = [[np.broadcast_to(st1[:, c, f][:, None, None], shp).astype(np.float32) for f in range(2)] for c in range(2)]
    if imag == "obs":
        fr = bv.sum(-1) - st1                                                   # (R, 2, 2F) fresh mass
        q = [[[np.broadcast_to(x[:, c, f][:, None, None], shp).astype(np.float32).copy() for x in (fr, st1)]
              for f in range(2)] for c in range(2)]                             # q[c][F][s]
    if rgrid is not None:
        nh = [np.broadcast_to(nhat0[:, c][:, None, None], shp).astype(np.int16).copy() for c in range(2)]
        ri = np.arange(R)[:, None, None]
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
    if imag == "obs":
        vals = np.arange(DIM, dtype=np.int8)
    for j in range(L):
        tau = t + j
        if j == 0:
            snd = [np.broadcast_to(root_s[0], shp), np.broadcast_to(root_s[1], shp)]
        else:
            if imag == "obs":
                S0 = q[0][0][1] * d0 + q[0][1][1] * d1
                S1 = q[1][0][1] * d0 + q[1][1][1] * d1
            else:
                S0 = bs[0][0] * d0 + bs[0][1] * d1
                S1 = bs[1][0] * d0 + bs[1][1] * d1
            sc0, sc1, thr = P4.pair_scores(barm, bprm, S0, S1, hz, tau, lft, K)
            el0, el1 = sc0 >= thr, sc1 >= thr
            s0 = el0 & (~el1 | (sc0 >= sc1))
            snd = [s0, el1 & ~s0]
            if j == 1 and s_code is not None:
                snd = [np.where(fx, sec_s[c], snd[c]) for c in range(2)]
        can = lft >= 1
        snd = [snd[0] & can, snd[1] & can]
        U = rng.random((nU, 2, R, 1, M), dtype=np.float32)
        if imag == "obs":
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
            if imag == "obs":                                                   # move likelihood: fresh vs stale
                hv_ = vals[None, None, None, :]
                if c == 0:
                    gx, gy = _greedy_to(ox[..., None], oy[..., None], hv_, w[0][..., None])
                else:
                    gx, gy = _greedy_to(ox[..., None], oy[..., None], w[1][..., None], hv_)
                match = ((gx == nx[..., None]) & (gy == ny[..., None])).astype(np.float32)   # (R, A, M, 7)
                if eps > 0:
                    nact = np.zeros(shp, np.float32)
                    for a_ in range(5):
                        nact += ((np.clip(ox + ACT[a_, 0], 0, DIM - 1) == nx)
                                 & (np.clip(oy + ACT[a_, 1], 0, DIM - 1) == ny))
                    match = (1 - eps) * match + eps * (nact / 5.0)[..., None]
                onc = vals[None, None, None, :] == cval[c][..., None]
                lf = (match * onc).sum(-1)
                ls = (match * ~onc).sum(-1) / (DIM - 1)
                for f in range(2):
                    q[c][f][0] = q[c][f][0] * lf
                    q[c][f][1] = q[c][f][1] * ls
                _qnorm(q[c])
        if proxy == "move":
            total += ((px[0] == cval[0]) & (py[0] == w[0])).astype(np.int16)
            total += (px[1] == w[1]) & (py[1] == cval[1])
        else:
            total += (~stale[0]).astype(np.int16) + ~stale[1]
        if j == L - 1:
            break
        for c in range(2):
            sc_ = snd[c]
            dv = sc_ & (U[0, c] >= np.where(F[c] > 0, e1, e0))
            held[c] = np.where(dv, cval[c], held[c])
            stale[c] = stale[c] & ~dv
            if imag == "obs":
                if sc_.any():                                                   # predictive marginal over delivery
                    for f, ef in ((0, e0), (1, e1)):
                        mv = np.where(sc_, q[c][f][1] * np.float32(1 - ef), 0)
                        q[c][f][1] = q[c][f][1] - mv
                        q[c][f][0] = q[c][f][0] + mv
                rc = Uo[c] < psi[:, c][:, None, None]                           # sampled receipt: reveals stale bit
                if rc.any():
                    for f in range(2):
                        q[c][f][0] = np.where(rc & stale[c], 0, q[c][f][0])
                        q[c][f][1] = np.where(rc & ~stale[c], 0, q[c][f][1])
                    _qnorm(q[c])
                a = [[q[c][0][s], q[c][1][s]] for s in range(2)]
                for s in range(2):
                    q[c][0][s] = a[s][0] * np.float32(TM[0, 0]) + a[s][1] * np.float32(TM[1, 0])
                    q[c][1][s] = a[s][0] * np.float32(TM[0, 1]) + a[s][1] * np.float32(TM[1, 1])
            else:
                a0, a1 = bs[c][0], bs[c][1]
                if sc_.any():
                    a0 = np.where(sc_, a0 * np.float32(e0), a0)
                    a1 = np.where(sc_, a1 * np.float32(e1), a1)
                bs[c][0] = a0 * np.float32(TM[0, 0]) + a1 * np.float32(TM[1, 0])
                bs[c][1] = a0 * np.float32(TM[0, 1]) + a1 * np.float32(TM[1, 1])
            F[c] = (U[1, c] < np.where(F[c] > 0, TM[1, 1], TM[0, 1])).astype(np.int8)
            nw = (U[3, c] * (DIM - 1)).astype(np.int8)
            if rgrid is None:
                sw_w = U[2, c] < ho[c]
            else:
                sw_w = U[2, c] < rgrid[ri, c, tau + 1, np.minimum(nh[c], NMAX)]
                nh[c] = nh[c] + sw_w
            w[c] = np.where(sw_w, nw + (nw >= w[c]), w[c]).astype(np.int8)
            swc = U[4, c] < hz[c]
            nc = (U[5, c] * (DIM - 1)).astype(np.int8)
            cval[c] = np.where(swc, nc + (nc >= cval[c]), cval[c]).astype(np.int8)
            stale[c] = stale[c] | swc
            if imag == "obs":
                for f in range(2):
                    q[c][f][1] = np.where(swc, q[c][f][0] + q[c][f][1], q[c][f][1])
                    q[c][f][0] = np.where(swc, 0, q[c][f][0])
            else:
                for f in range(2):
                    bs[c][f] = np.where(swc, pF[:, c, j + 1, f][:, None, None], bs[c][f])
        lft = lft - (snd[0] | snd[1])
    Q = total.mean(2)
    if s_code is not None:
        Q = Q.reshape(R, A1, 4).max(-1)
    return Q


def _greedy_to(px, py, tx, ty):
    dx, dy = tx - px, ty - py
    ax, ay = np.abs(dx), np.abs(dy)
    mx = (ax >= ay) & (ax > 0)
    my = ~mx & (ay > 0)
    return px + np.sign(dx) * mx, py + np.sign(dy) * my


def _qnorm(qc):
    tot = qc[0][0] + qc[0][1] + qc[1][0] + qc[1][1]
    ok = tot > 0
    inv = np.where(ok, 1.0 / np.where(ok, tot, 1.0), 0.0).astype(np.float32)
    for f in range(2):
        for s in range(2):
            qc[f][s] = np.where(ok, qc[f][s] * inv, np.float32(0.25))


# ------------------------------------------------------------------ simulator
def simulate5(data, arm, param=None, K=4, joint=True, record=False, timing=None, rho_model=None, wmode="filter",
              imag="open", record_w=False, eval_models=(), roll_stream_obs=500_000):
    """pref4.simulate (all arms) with the extensions in the module doc. With rho_model None, wmode 'filter', imag
    'open' and no recording it reproduces pref4.simulate exactly (tested)."""
    E, V, eps = data["E"], data["V"], data["eps"]
    gv, sw, okc, badc = data["gv"], data["sw"], data["ok_ch"], data["bad_ch"]
    hz = data["hz"]
    ei = np.arange(E)[:, None, None]
    ai = np.arange(N)[None, :, None]
    pos = data["pos0"].copy()
    hv = np.zeros((E, N, 2), np.int64)
    c = np.zeros((E, N, 2), np.int64)
    filt = arm in P4.FILTER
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
    gvr = gv[:, R_IDX, K_IDX]
    t_start = time.perf_counter()
    t_roll, n_roll = 0.0, 0
    regime = data["regime"]
    W = DIM if arm in P4.W7 else 1
    use_rho = rho_model is not None and not isinstance(rho_model, Hazard)
    if filt:
        e_l, TM, _ = link_model(regime)
        dS = 1 - e_l
        fl = Filter(E, V, regime, hz, eps, W)
    need_feat = record_w or use_rho or len(eval_models) > 0
    shadow = None
    if need_feat and not (filt and W > 1 and not use_rho):
        shadow = Filter(E, V, regime, hz, eps, DIM)                    # hazard filter: feature source
    featf = shadow if shadow is not None else (fl if filt else None)
    evf = [Filter(E, V, regime, hz, eps, DIM, m) for m in eval_models]
    sfe = static_feats(K, hz, regime, eps)
    stat = np.zeros((E, N, 2))
    send_log = np.zeros((E, N, 2, T), bool) if record else None
    stale_log = np.zeros((E, N, 2, T), bool) if record else None
    left_log = np.zeros((E, N, T)) if record else None
    wrec = dict(X=[], y=[], pw=[], pw_eval=[], ll_eval=[], rho_eval=[]) if record_w else None
    w_prev = w_true(gv, hv)
    Xf = None
    for t in range(T):
        if t >= 1:
            c = c + sw[:, :, :, t]
        c_ch = c[:, R_IDX, K_IDX]
        hv_ch = hv[:, R_IDX, K_IDX]
        wt = w_true(gv, hv)
        if t >= 1:
            moved_r = (pos[:, R_IDX] != prev_pos[:, R_IDX]).any(-1)
            stat = np.where(moved_r, 0.0, stat + 1.0)
            if featf is not None and featf is not (fl if filt else None):
                featf.observe(rec_arr, rec_val, prev_pos, pos, gvr)
            if filt:
                fl.observe(rec_arr, rec_val, prev_pos, pos, gvr)
            for ef in evf:
                ef.observe(rec_arr, rec_val, prev_pos, pos, gvr, track_ll=True)
            if featf is not None:
                Xf = features(t, featf, stat, left, K, receipts, sfe)
            rho = rho_model.rho(Xf.reshape(-1, Xf.shape[-1])).reshape(E, N, 2) if use_rho else None
            if record_w:
                wrec["X"].append(Xf.astype(np.float32))
                wrec["y"].append(wt != w_prev)
                wrec["ll_eval"].append(np.stack([ef.move_ll for ef in evf], 0) if evf else np.zeros((0, E, N, 2)))
                wrec["rho_eval"].append(np.stack([m.rho(Xf.reshape(-1, Xf.shape[-1])).reshape(E, N, 2)
                                                  for m in eval_models], 0) if evf else np.zeros((0, E, N, 2)))
            if shadow is not None:
                shadow.predict(sent_prev, c_prev)
            if filt:
                fl.predict(sent_prev, c_prev, rho)
            for ef, m in zip(evf, eval_models):
                ef.predict(sent_prev, c_prev, None if isinstance(m, Hazard) else
                           m.rho(Xf.reshape(-1, Xf.shape[-1])).reshape(E, N, 2))
            if record_w:
                def pw_of(f_):
                    return np.take_along_axis(f_.b.sum((3, 4)), wt[..., None], -1)[..., 0]
                wrec["pw"].append(pw_of(featf).astype(np.float32))
                wrec["pw_eval"].append(np.stack([pw_of(ef) for ef in evf], 0).astype(np.float32) if evf
                                       else np.zeros((0, E, N, 2), np.float32))
        w_prev = wt
        if filt and arm == "REFKL":
            Ft = badc[:, :, :, t].astype(np.int64)
            fl.condition((np.arange(2) == Ft[..., None])[..., None, None])
        if filt and arm in ("REFK", "REFKL"):
            fl.condition((vr == hv_ch[..., None])[:, :, :, None, :, None])
        if record:
            left_log[..., t] = left
        # ---------------- decision
        if filt:
            b = fl.b
            bv = b.sum(5)
            stl = (vr < c_ch[..., None])[:, :, :, None, :]
            if joint or arm not in ("RF", "RFB", "REFK", "REFKL"):
                S = np.round((bv * stl * dS[:, None]).sum((3, 4)), 12)
            else:
                p_st = (bv * stl).sum((3, 4))
                p_del = (bv.sum(4) * dS).sum(3)
                S = np.round(p_st * p_del, 12)
            if arm in ("REFK", "REFKL"):
                elig, pri = S >= param, S
            elif not roll:
                pri, elig = P4.base_scores(arm, param, S, hz, t, left, K)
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
                            if wmode != "filter":                        # privileged: current state only
                                comps = PRIV_COMPS[wmode]
                                msk = np.ones(bel.shape, bool)           # full shape: the z = 0 fallback is normalised
                                if "w" in comps:
                                    msk = msk & (np.arange(W) == wt[e_, a_][..., None])[:, :, None, None, :]
                                if "F" in comps:
                                    msk = msk & (np.arange(2) == badc[e_, a_, :, t][..., None])[:, :, :, None, None]
                                if "v" in comps:
                                    msk = msk & (vr == hv_ch[e_, a_][..., None])[:, :, None, :, None]
                                bm = bel * msk
                                z = bm.sum((2, 3, 4), keepdims=True)
                                bel = np.where(z > 0, bm / np.where(z > 0, z, 1.0), msk / msk.sum((2, 3, 4), keepdims=True))
                            rg, nh0, psi = None, None, None
                            if use_rho:
                                ctx = Xf[e_, a_] if Xf is not None else features(0, featf, stat, left, K, receipts, sfe)[e_, a_]
                                rg = rho_model.grid(ctx, t)
                                nh0 = np.minimum(featf.nchg[e_, a_], NMAX).astype(np.int64)
                            if imag == "obs":
                                psi = (receipts[e_, a_] + 1.0) / (t + 2.0)
                            Q = rollout5(bel, gk_all[e_, a_], c_ch[e_, a_], posc[e_, a_], left[e_, a_], t, hz, e_l,
                                         TM, eps, param["base"], K, roots,
                                         P4.rollout_rng(data["seeds"], t, 1000 * g + bi), M=param.get("M", 128),
                                         steps=2 if arm == "ROLL2" else 1, proxy=param.get("proxy", "move"),
                                         rgrid=rg, nhat0=nh0, imag=imag, psi=psi,
                                         rng_obs=P4.rollout_rng(data["seeds"], t, roll_stream_obs + 1000 * g + bi)
                                         if imag == "obs" else None)
                            Q = np.round(Q, 9)
                            best[ii] = roots[np.arange(len(ii)), np.argmax(Q, 1)]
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
        hb = c if arm == "REFC" else hv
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
        out.update(P4.fact_stats(send_log, stale_log, left_log))
        out["send_log"] = send_log
    if record_w:
        out["wrec"] = {k: np.array(v) for k, v in wrec.items()}      # (T - 1, [models,] E, N, 2[, F])
    if timing is not None:
        timing["wall_s"] = timing.get("wall_s", 0.0) + time.perf_counter() - t_start
        timing["roll_s"] = timing.get("roll_s", 0.0) + t_roll
        timing["n_roll"] = timing.get("n_roll", 0) + n_roll
        timing["n_dec"] = timing.get("n_dec", 0) + E * N * T
    return out


def run_chunked5(data, arm, param, K, chunk=1000, **kw):
    E = data["E"]
    outs = [simulate5(P4.slice_data(data, slice(i, i + chunk)), arm, param, K, **kw) for i in range(0, E, chunk)]
    res = {}
    for k in outs[0]:
        if k == "wrec":
            res[k] = {kk: np.concatenate([o[k][kk] for o in outs], axis=-4 if outs[0][k][kk].ndim >= 4 and
                                         kk == "X" else (-3)) for kk in outs[0][k]}
        else:
            res[k] = np.concatenate([o[k] for o in outs])
    return res
