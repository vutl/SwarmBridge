"""Exp C1 target predictors for the C0 planner.

Each predictor maps the planner's causal inputs (fleet-best track mean bm (Nt,4) and
covariance bP (Nt,4,4), located mask, look-ahead times tau (H,) in sim steps) to
  mean    (H, Nt, 2)   predicted positions (used for goal candidates and, without samples,
                       for detection geometry)
  samples (M, H, Nt, 2) or None   (detection probability is averaged over samples)
  located (Nt,) bool   (only the privileged-observed predictor changes it)

Only `PrivObservedPredictor` receives future truth, and it masks it to targets that have
been observed at least once (any UAV has / had a local track).
"""
from __future__ import annotations

import numpy as np

from sim import Params, target_step, project_out


def ou_mean_positions(pos, vel, rho, dt, ks):
    """E[x_{t+k} | x_t, v_t] for v_{t+1} = rho v_t + noise, x_{t+1} = x_t + dt v_{t+1}.

    pos, vel: (..., 2); ks: (H,) integer steps. Returns (H, ..., 2).
    """
    ks = np.asarray(ks, float)
    g = ks if rho >= 1.0 else rho * (1.0 - rho ** ks) / (1.0 - rho)
    g = g.reshape((-1,) + (1,) * np.ndim(pos))
    return pos[None] + dt * g * vel[None]


def ou_mean_velocity(vel, rho, ks):
    ks = np.asarray(ks, float).reshape((-1,) + (1,) * np.ndim(vel))
    return rho ** ks * vel[None]


def mirror_project(pos, p: Params, obs_c, obs_r):
    """Border mirroring + radial push-out of obstacles, applied to predicted points."""
    x = np.array(pos, float)
    for _ in range(2):
        x = np.where(x < 0, -x, x)
        x = np.where(x > p.L, 2 * p.L - x, x)
    return project_out(x, obs_c, obs_r, p.L, margin=1.0)


class CVPredictor:
    """C1-0 reference (same formula as the C0 planner)."""
    name = "cv"
    needs_future = False

    def reset(self, st):
        self.st, self.p = st, st.params

    def predict(self, ob, fut, bm, bP, located, tau):
        p = self.p
        mean = np.clip(bm[None, :, :2] + tau[:, None, None] * p.dt * bm[None, :, 2:], 0, p.L)
        return mean, None, located


class OUMeanPredictor(CVPredictor):
    """C1-1: known OU conditional mean, with border mirroring and obstacle push-out."""
    name = "ou_mean"

    def predict(self, ob, fut, bm, bP, located, tau):
        p = self.p
        mean = ou_mean_positions(bm[:, :2], bm[:, 2:], p.tgt_rho, p.dt, tau)
        return mirror_project(mean, p, self.st.obs_c, self.st.obs_r), None, located


class OUSamplePredictor(CVPredictor):
    """C1-2 (reflect=False) / C1-3 (reflect=True): OU stochastic rollouts, M samples.

    Initial state ~ N(bm, bP) (the fleet-best track); true OU noise; C1-3 propagates every
    sim step with the simulator's own target_step (border and obstacle reflection), C1-2
    integrates freely and clips the evaluated positions to the area (as C1-0 does).
    """

    def __init__(self, M=8, reflect=False):
        self.M, self.reflect = M, reflect
        self.name = "ou_reflect" if reflect else "ou_samples"

    def reset(self, st):
        super().reset(st)
        self.rng = np.random.default_rng([st.seed, 4242, int(self.reflect)])

    def predict(self, ob, fut, bm, bP, located, tau):
        p = self.p
        Nt = bm.shape[0]
        M = self.M
        P = 0.5 * (bP + np.swapaxes(bP, -1, -2))
        P = np.where(np.isfinite(P), P, 0.0)
        P = np.minimum(P, 1e4)  # unlocated tracks: bounded spread (they are not used anyway)
        try:
            Lc = np.linalg.cholesky(P + 1e-6 * np.eye(4))
        except np.linalg.LinAlgError:
            w, V = np.linalg.eigh(P)
            Lc = V * np.sqrt(np.clip(w, 0, None))[..., None, :]
        x0 = bm[None] + np.einsum("nij,mnj->mni", Lc, self.rng.standard_normal((M, Nt, 4)))
        pos = x0[..., :2].copy()
        vel = x0[..., 2:].copy()
        if not self.reflect:
            pos = np.clip(pos, 0, p.L)
        else:
            pos = project_out(pos, self.st.obs_c, self.st.obs_r, p.L, margin=1.0)
        out = np.zeros((M, len(tau), Nt, 2))
        k = np.sqrt(1 - p.tgt_rho ** 2) * p.tgt_speed / np.sqrt(2)
        t_max = int(tau[-1])
        want = {int(t): h for h, t in enumerate(tau)}
        for t in range(1, t_max + 1):
            eps = self.rng.standard_normal((M, Nt, 2))
            if self.reflect:
                pos, vel = target_step(pos, vel, eps, p, self.st.obs_c, self.st.obs_r)
            else:
                vel = p.tgt_rho * vel + k * eps
                pos = pos + vel * p.dt
            if t in want:
                out[:, want[t]] = pos if self.reflect else np.clip(pos, 0, p.L)
        return out.mean(0), out, located


class PrivObservedPredictor(OUMeanPredictor):
    """C1-5 (PRIVILEGED): true future positions for targets observed at least once so far;
    never-observed targets use the OU mean (C1-1). Observed targets count as located."""
    name = "priv_observed"
    needs_future = True

    def reset(self, st):
        super().reset(st)
        self.seen = np.zeros(st.params.n_tgt, bool)

    def predict(self, ob, fut, bm, bP, located, tau):
        self.seen |= ob.loc_has.any(0) | ob.rx_has
        mean, _, _ = super().predict(ob, None, bm, bP, located, tau)
        idx = np.minimum(tau, len(fut) - 1)
        true = fut[idx]                                     # (H, Nt, 2)
        mean = np.where(self.seen[None, :, None], true, mean)
        return mean, None, located | self.seen


# ------------------------------------------------------------------ learned (C1-4)
N_HIST = 3          # past best-estimate velocities used (t-1, t-2, t-3)


def mlp_features(p: Params, st, bm, bstd, hist_v):
    """Track-history features (no truth). bm (Nt,4); bstd (Nt,); hist_v (N_HIST, Nt, 2)."""
    s = max(p.tgt_speed, 0.5)
    pos, vel = bm[:, :2], bm[:, 2:]
    f = [vel / s, (vel[None] - hist_v).transpose(1, 0, 2).reshape(len(bm), -1) / s,
         pos / p.L, (p.L - pos) / p.L]
    if len(st.obs_r):
        v = pos[:, None, :] - st.obs_c[None]
        n = np.linalg.norm(v, axis=-1)
        surf = n - st.obs_r[None]
        j = np.argmin(surf, 1)
        ar = np.arange(len(bm))
        dvec = v[ar, j] / np.maximum(n[ar, j, None], 1e-9)
        dist = surf[ar, j]
        f += [dvec, np.minimum(dist, 300.0)[:, None] / 100.0]
    else:
        f += [np.zeros((len(bm), 2)), np.full((len(bm), 1), 3.0)]
    f += [np.minimum(bstd, 100.0)[:, None] / 50.0,
          np.full((len(bm), 1), p.tgt_speed / 10.0), np.full((len(bm), 1), p.tgt_rho)]
    return np.concatenate(f, 1).astype(np.float32)


class MLPPredictor(CVPredictor):
    """C1-4: MLP on track-history features -> displacement at the planner's look-ahead times."""
    name = "mlp"

    def __init__(self, weights_path):
        self.path = weights_path
        W = np.load(weights_path)
        self.layers = [(W[f"W{i}"], W[f"b{i}"]) for i in range(int(W["n_layers"]))]
        self.tau_trained = W["tau"]
        self.mu, self.sd, self.out_scale = W["mu"], W["sd"], float(W["out_scale"])

    def reset(self, st):
        super().reset(st)
        self.hist = None

    def forward(self, X):
        h = (X - self.mu) / self.sd
        for i, (W, b) in enumerate(self.layers):
            h = h @ W + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        return h * self.out_scale

    def predict(self, ob, fut, bm, bP, located, tau):
        p = self.p
        assert np.array_equal(np.asarray(tau), self.tau_trained)
        if self.hist is None:
            self.hist = np.repeat(bm[None, :, 2:], N_HIST, 0)
        bstd = np.sqrt(np.maximum(bP[:, 0, 0] + bP[:, 1, 1], 0.0))
        X = mlp_features(p, self.st, bm, bstd, self.hist)
        disp = self.forward(X).reshape(len(bm), len(tau), 2).transpose(1, 0, 2)
        mean = np.clip(bm[None, :, :2] + disp, 0, p.L)
        self.hist = np.concatenate([bm[None, :, 2:], self.hist[:-1]], 0)
        return mean, None, located
