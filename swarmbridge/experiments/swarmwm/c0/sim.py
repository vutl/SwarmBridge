"""Exp C0: abstract closed-loop multi-UAV target-tracking simulator (pure numpy).

World: square [0, L]^2, ground BS (receiver), N UAVs, M moving targets, disc obstacles
that block line of sight and are no-fly zones.

Per step t (dt = 1 s):
  1. the controller observes the causal state at t (UAV poses, local tracks after the
     detections at t, receiver belief known through ACKs) and returns
     (velocities, messages);
  2. messages are sent from the current poses over a distance-dependent Bernoulli link
     (at most k_msg per UAV per step); delivered tracks update the receiver;
  3. reward at t = -tracking cost (receiver belief vs truth) - energy - comm cost;
  4. UAVs and targets move to t+1, all Kalman filters predict, UAVs detect at t+1.

Common random numbers: target trajectories, obstacles, start poses, link uniforms
(per step, UAV, message slot), detection uniforms and measurement-noise normals are
drawn from the episode seed only, so every policy faces the same world and the same
link/detection randomness.

Causal information is enforced by the API: `Sim.observation()` returns an
`Observation` built only from quantities known at t; future target states live in the
private `Episode._traj` and are exposed only by `Sim.privileged_observation()`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict, field

import numpy as np


# ----------------------------------------------------------------------------- params
@dataclass(frozen=True)
class Params:
    name: str = "base"
    L: float = 1000.0          # side of the square area [m]
    n_uav: int = 4
    n_tgt: int = 12
    T: int = 200               # steps per episode
    dt: float = 1.0            # [s]
    v_max: float = 15.0        # UAV max speed [m/s]
    tgt_speed: float = 5.0     # RMS target speed [m/s] (OU velocity)
    tgt_rho: float = 0.95      # OU velocity correlation per step
    fov: float = 150.0         # sensing radius [m]
    pd_max: float = 0.9        # detection probability at zero range
    pd_alpha: float = 0.5      # p_d(d) = pd_max * (1 - alpha (d/fov)^2), d <= fov, LoS clear
    sig0: float = 1.5          # measurement noise std sigma(d) = sig0 + sig1 * d [m]
    sig1: float = 0.02
    n_obs: int = 8             # number of disc obstacles (occluders, no-fly)
    obs_rmin: float = 40.0
    obs_rmax: float = 80.0
    bs_x: float = 0.0          # BS (receiver) position
    bs_y: float = 0.0
    link_perfect: bool = False
    link_pmax: float = 0.95    # p_link(d) = pmax / (1 + exp((d - d50) / w))
    link_d50: float = 600.0
    link_w: float = 100.0
    k_msg: int = 2             # messages per UAV per step
    e_cap: float = 100.0       # error cap [m]; no receiver estimate -> e_cap
    miss_tau: float = 20.0     # miss if receiver error > miss_tau [m]
    lam_E: float = 0.01        # energy weight, energy_t = mean_i (|v_i| / v_max)^2
    lam_C: float = 0.002       # cost per attempted message

    @property
    def bs(self):
        return np.array([self.bs_x, self.bs_y])

    def to_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------- geometry
def los_clear(P, Q, obs_c, obs_r):
    """True where segment P-Q does not intersect any obstacle disc.

    P, Q: arrays (..., 2), broadcastable. obs_c: (M, 2), obs_r: (M,).
    """
    P = np.asarray(P, float)
    Q = np.asarray(Q, float)
    shape = np.broadcast_shapes(P.shape, Q.shape)[:-1]
    if len(obs_r) == 0:
        return np.ones(shape, bool)
    P = np.broadcast_to(P, shape + (2,))[..., None, :]
    Q = np.broadcast_to(Q, shape + (2,))[..., None, :]
    d = Q - P
    f = P - obs_c
    dd = np.sum(d * d, -1)
    tt = np.clip(-np.sum(f * d, -1) / np.maximum(dd, 1e-12), 0.0, 1.0)
    closest = f + tt[..., None] * d
    blocked = np.sum(closest * closest, -1) < obs_r ** 2
    return ~np.any(blocked, -1)


def project_out(pos, obs_c, obs_r, L, margin=1.0):
    """Clip to the area and push points out of obstacle discs (radially)."""
    pos = np.clip(np.asarray(pos, float), 0.0, L)
    for c, r in zip(obs_c, obs_r):
        v = pos - c
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        inside = n[..., 0] < r + margin
        if np.any(inside):
            safe = np.where(n > 1e-9, v / np.maximum(n, 1e-9), np.array([1.0, 0.0]))
            pos = np.where(inside[..., None], c + safe * (r + margin), pos)
    return np.clip(pos, 0.0, L)


def move_uav(pos, vel, p: Params, obs_c, obs_r):
    """Kinematics shared by the simulator and the planners."""
    vel = np.asarray(vel, float)
    sp = np.linalg.norm(vel, axis=-1, keepdims=True)
    vel = np.where(sp > p.v_max, vel * (p.v_max / np.maximum(sp, 1e-12)), vel)
    return project_out(pos + vel * p.dt, obs_c, obs_r, p.L)


def p_detect(p: Params, d, clear):
    pd = p.pd_max * (1.0 - p.pd_alpha * (d / p.fov) ** 2)
    return np.where((d <= p.fov) & clear, np.clip(pd, 0.0, 1.0), 0.0)


def p_link(p: Params, uav_pos):
    uav_pos = np.asarray(uav_pos, float)
    if p.link_perfect:
        return np.ones(uav_pos.shape[:-1])
    d = np.linalg.norm(uav_pos - p.bs, axis=-1)
    return p.link_pmax / (1.0 + np.exp((d - p.link_d50) / p.link_w))


def meas_sigma(p: Params, d):
    return p.sig0 + p.sig1 * d


def target_step(pos, vel, eps, p: Params, obs_c, obs_r):
    """One step of the target dynamics (OU velocity, border and obstacle reflection).

    pos, vel, eps: (..., 2); eps ~ N(0, I). Used by the simulator and by the C1 predictors.
    Returns new (pos, vel); the inputs are not modified.
    """
    k = np.sqrt(1 - p.tgt_rho ** 2) * p.tgt_speed / np.sqrt(2)
    vel = p.tgt_rho * vel + k * eps
    new = pos + vel * p.dt
    for ax in range(2):
        x = new[..., ax]
        vv = vel[..., ax]
        lo = x < 0
        hi = x > p.L
        x[lo] = -x[lo]
        x[hi] = 2 * p.L - x[hi]
        vv[lo | hi] *= -1
    for c, r in zip(obs_c, obs_r):
        v = new - c
        n = np.linalg.norm(v, axis=-1)
        ins = n < r + 1.0
        if np.any(ins):
            nrm = v[ins] / np.maximum(n[ins][:, None], 1e-9)
            new[ins] = c + nrm * (r + 1.0)
            vn = np.sum(vel[ins] * nrm, 1, keepdims=True)
            vel[ins] = vel[ins] - 2 * np.minimum(vn, 0) * nrm
    return new, vel


# ----------------------------------------------------------------------------- Kalman
def cv_matrices(p: Params):
    dt = p.dt
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    sa = max(0.05, np.sqrt(1 - p.tgt_rho ** 2) * p.tgt_speed / np.sqrt(2)) / dt
    q = sa ** 2 * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
    Q = np.zeros((4, 4))
    for a, b in ((0, 2), (1, 3)):
        Q[np.ix_([a, b], [a, b])] = q
    return F, Q


def kf_predict(m, P, F, Q):
    m = m @ F.T
    P = F @ P @ F.T + Q
    return m, P


def kf_update(m, P, z, r2):
    """Position update, vectorised. m (...,4), P (...,4,4), z (...,2), r2 (...) variance."""
    S = P[..., :2, :2] + r2[..., None, None] * np.eye(2)
    K = P[..., :, :2] @ np.linalg.inv(S)                       # (...,4,2)
    innov = z - m[..., :2]
    m2 = m + np.einsum("...ij,...j->...i", K, innov)
    P2 = P - K @ P[..., :2, :]
    P2 = 0.5 * (P2 + np.swapaxes(P2, -1, -2))
    return m2, P2


def pos_err_std(P):
    return np.sqrt(np.maximum(P[..., 0, 0] + P[..., 1, 1], 0.0))


# ---------------------------------------------------------------------------- episode
class Episode:
    """All exogenous randomness of one episode (common random numbers)."""

    def __init__(self, p: Params, seed: int):
        self.seed = int(seed)
        rng = np.random.default_rng([self.seed, 0])
        self.obs_c, self.obs_r = self._obstacles(p, rng)
        self._traj = self._targets(p, rng)                      # (T+1, Nt, 2) private
        ang = rng.uniform(0, np.pi / 2, p.n_uav)
        start = p.bs + np.stack([np.cos(ang), np.sin(ang)], -1) * rng.uniform(20, 60, (p.n_uav, 1))
        self.uav0 = project_out(start, self.obs_c, self.obs_r, p.L)
        rl = np.random.default_rng([self.seed, 1])
        self.U_link = rl.random((p.T, p.n_uav, p.k_msg))
        rd = np.random.default_rng([self.seed, 2])
        self.U_det = rd.random((p.T + 1, p.n_uav, p.n_tgt))
        self.Z = rd.standard_normal((p.T + 1, p.n_uav, p.n_tgt, 2))

    @staticmethod
    def _obstacles(p, rng):
        cs, rs = [], []
        tries = 0
        while len(cs) < p.n_obs and tries < 5000:
            tries += 1
            r = rng.uniform(p.obs_rmin, p.obs_rmax)
            c = rng.uniform(100, p.L - 100, 2)
            if np.linalg.norm(c - p.bs) < 150 + r:
                continue
            if any(np.linalg.norm(c - c2) < r + r2 + 30 for c2, r2 in zip(cs, rs)):
                continue
            cs.append(c)
            rs.append(r)
        return np.array(cs).reshape(-1, 2), np.array(rs)

    def _targets(self, p, rng):
        Nt = p.n_tgt
        pos = rng.uniform(10, p.L - 10, (Nt, 2))
        for _ in range(50):
            pos2 = project_out(pos, self.obs_c, self.obs_r, p.L, margin=5.0)
            if np.allclose(pos2, pos):
                break
            pos = pos2
        sd = p.tgt_speed / np.sqrt(2)
        vel = rng.standard_normal((Nt, 2)) * sd
        traj = np.zeros((p.T + 1, Nt, 2))
        traj[0] = pos
        for t in range(1, p.T + 1):
            pos, vel = target_step(pos, vel, rng.standard_normal((Nt, 2)), p, self.obs_c, self.obs_r)
            traj[t] = pos
        return traj


# ------------------------------------------------------------------------ observation
@dataclass(frozen=True)
class Static:
    """Public, time-invariant knowledge given to every controller at reset."""
    params: Params
    obs_c: np.ndarray
    obs_r: np.ndarray
    seed: int


@dataclass(frozen=True)
class Observation:
    """Causal information at step t. No field depends on target states after t."""
    t: int
    uav_pos: np.ndarray        # (Nu, 2)
    loc_m: np.ndarray          # (Nu, Nt, 4) local CV-KF tracks (own detections only)
    loc_P: np.ndarray          # (Nu, Nt, 4, 4)
    loc_has: np.ndarray        # (Nu, Nt) bool
    rx_m: np.ndarray           # (Nt, 4) receiver belief (known to the fleet via ACKs)
    rx_P: np.ndarray           # (Nt, 4, 4)
    rx_has: np.ndarray         # (Nt,) bool
    det: np.ndarray            # (Nu, Nt) bool, detections at t


OBS_FIELDS = ("t", "uav_pos", "loc_m", "loc_P", "loc_has", "rx_m", "rx_P", "rx_has", "det")


@dataclass(frozen=True)
class PrivilegedObservation:
    obs: Observation
    future_tgt: np.ndarray     # (T+1-t, Nt, 2): true target positions at t, t+1, ..., T


# -------------------------------------------------------------------------- simulator
class Sim:
    def __init__(self, p: Params, seed: int):
        self.p = p
        self.ep = Episode(p, seed)
        self.F, self.Q = cv_matrices(p)
        Nu, Nt = p.n_uav, p.n_tgt
        self.t = 0
        self.uav = self.ep.uav0.copy()
        self.loc_m = np.zeros((Nu, Nt, 4))
        self.loc_P = np.tile(np.eye(4) * 1e6, (Nu, Nt, 1, 1))
        self.loc_has = np.zeros((Nu, Nt), bool)
        self.rx_m = np.zeros((Nt, 4))
        self.rx_P = np.tile(np.eye(4) * 1e6, (Nt, 1, 1))
        self.rx_has = np.zeros(Nt, bool)
        self.det = np.zeros((Nu, Nt), bool)
        self.log = {k: [] for k in ("c_track", "miss", "energy", "n_msg", "n_deliv", "reward", "err_mean")}
        self._detect()

    @property
    def static(self):
        return Static(self.p, self.ep.obs_c.copy(), self.ep.obs_r.copy(), self.ep.seed)

    # -- sensing
    def _detect(self):
        p, t = self.p, self.t
        X = self.ep._traj[t]
        d = np.linalg.norm(self.uav[:, None, :] - X[None, :, :], axis=-1)
        clear = los_clear(self.uav[:, None, :], X[None, :, :], self.ep.obs_c, self.ep.obs_r)
        pd = p_detect(p, d, clear)
        det = self.ep.U_det[t] < pd
        sig = meas_sigma(p, d)
        z = X[None] + sig[..., None] * self.ep.Z[t]
        r2 = sig ** 2
        new = det & ~self.loc_has
        upd = det & self.loc_has
        if np.any(new):
            init_m = np.concatenate([z, np.zeros_like(z)], -1)
            vv = p.tgt_speed ** 2 / 2 + 0.01
            init_P = np.zeros(d.shape + (4, 4))
            init_P[..., 0, 0] = init_P[..., 1, 1] = r2
            init_P[..., 2, 2] = init_P[..., 3, 3] = vv
            self.loc_m[new] = init_m[new]
            self.loc_P[new] = init_P[new]
            self.loc_has[new] = True
        if np.any(upd):
            m2, P2 = kf_update(self.loc_m[upd], self.loc_P[upd], z[upd], r2[upd])
            self.loc_m[upd] = m2
            self.loc_P[upd] = P2
        self.det = det

    # -- views
    def observation(self) -> Observation:
        return Observation(self.t, self.uav.copy(), self.loc_m.copy(), self.loc_P.copy(),
                           self.loc_has.copy(), self.rx_m.copy(), self.rx_P.copy(),
                           self.rx_has.copy(), self.det.copy())

    def privileged_observation(self) -> PrivilegedObservation:
        return PrivilegedObservation(self.observation(), self.ep._traj[self.t:].copy())

    def receiver_error(self):
        err = np.linalg.norm(self.rx_m[:, :2] - self.ep._traj[self.t], axis=1)
        return np.where(self.rx_has, err, np.inf)

    # -- transition
    def step(self, vel, msgs):
        p, t = self.p, self.t
        assert t < p.T, "episode finished"
        vel = np.asarray(vel, float).reshape(p.n_uav, 2)
        pl = p_link(p, self.uav)
        slot = np.zeros(p.n_uav, int)
        deliv = []
        for (i, j) in msgs:
            i, j = int(i), int(j)
            if slot[i] >= p.k_msg:
                raise ValueError(f"UAV {i} exceeds k_msg={p.k_msg}")
            if not self.loc_has[i, j]:
                raise ValueError(f"UAV {i} has no track for target {j}")
            k = slot[i]
            slot[i] += 1
            if self.ep.U_link[t, i, k] < pl[i]:
                deliv.append((i, j))
        for (i, j) in deliv:  # receiver keeps the better (smaller trace) estimate
            tr_new = np.trace(self.loc_P[i, j][:2, :2])
            if (not self.rx_has[j]) or tr_new < np.trace(self.rx_P[j][:2, :2]):
                self.rx_m[j] = self.loc_m[i, j]
                self.rx_P[j] = self.loc_P[i, j]
                self.rx_has[j] = True
        n_msg = int(slot.sum())
        # reward at t
        err = self.receiver_error()
        errc = np.minimum(err, p.e_cap)
        c_track = float(np.mean(errc) / p.e_cap)
        miss = float(np.mean(err > p.miss_tau))
        sp = np.minimum(np.linalg.norm(vel, axis=1), p.v_max)
        energy = float(np.mean((sp / p.v_max) ** 2))
        reward = -c_track - p.lam_E * energy - p.lam_C * n_msg
        for k, v in (("c_track", c_track), ("miss", miss), ("energy", energy), ("n_msg", n_msg),
                     ("n_deliv", len(deliv)), ("reward", reward), ("err_mean", float(np.mean(errc)))):
            self.log[k].append(v)
        # move and sense
        self.uav = move_uav(self.uav, vel, p, self.ep.obs_c, self.ep.obs_r)
        self.t += 1
        self.loc_m, self.loc_P = kf_predict(self.loc_m, self.loc_P, self.F, self.Q)
        self.rx_m, self.rx_P = kf_predict(self.rx_m, self.rx_P, self.F, self.Q)
        self._detect()
        return reward


def run_episode(p: Params, seed: int, policy):
    sim = Sim(p, seed)
    policy.reset(sim.static)
    ctimes = []
    for _ in range(p.T):
        ob = sim.privileged_observation() if getattr(policy, "privileged", False) else sim.observation()
        t0 = time.perf_counter()
        vel, msgs = policy.act(ob)
        ctimes.append(time.perf_counter() - t0)
        sim.step(vel, msgs)
    L = {k: np.asarray(v, float) for k, v in sim.log.items()}
    return {
        "reward": float(L["reward"].mean()),
        "c_track": float(L["c_track"].mean()),
        "miss": float(L["miss"].mean()),
        "err_mean": float(L["err_mean"].mean()),
        "energy": float(L["energy"].mean()),
        "msgs": float(L["n_msg"].mean()),
        "deliv": float(L["n_deliv"].mean()),
        "ctrl_ms": float(np.mean(ctimes) * 1e3),
        "ctrl_ms_p95": float(np.percentile(ctimes, 95) * 1e3),
    }, sim
