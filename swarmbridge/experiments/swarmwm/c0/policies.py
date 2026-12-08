"""Exp C0 controllers.

Every controller returns (velocities (Nu,2), messages [(uav, target), ...]).
All controllers share the same myopic communication rule (`comm_greedy`), so the
policy differences below come from flight only:

  hover      UAVs stay at the launch site (simple baseline)
  random     random-heading flight (simple baseline)
  patrol     (a)  DECOUPLED: sector boustrophedon coverage flight, target- and link-blind
  percep     (a2) DECOUPLED, active: belief-driven MPC that maximises the fleet's own
                  tracking quality; link-blind and receiver-blind (p_link = 1 in planning)
  joint      (b)  CAUSAL JOINT: receiver-belief-aware MPC over flight with the link model
                  (expected delivery), target motion in expectation, no future knowledge
  priv       (c)  PRIVILEGED MPC: same planner but with the true future target trajectories

Causal controllers receive `Observation` only (see sim.Sim.observation); `priv` declares
`privileged = True` and receives `PrivilegedObservation`.
"""
from __future__ import annotations

import numpy as np

from sim import (Params, Static, Observation, PrivilegedObservation, los_clear, move_uav,
                 p_detect, p_link, pos_err_std, cv_matrices, meas_sigma, project_out)


# ---------------------------------------------------------------- shared comm rule
def comm_greedy(ob: Observation, p: Params, h_persist: float = 5.0):
    """Myopic receiver-aware message selection (identical for all controllers).

    value(i, j) = p_link_i * [f(rx_j) - f(local_ij)]^+ * h_persist / Nt, f = capped error std / e_cap.
    Greedy over pairs, at most k_msg per UAV, residual (1 - p_link) for repeated targets,
    send only if value > lam_C (the per-message cost).
    """
    Nu, Nt = ob.loc_has.shape
    pl = p_link(p, ob.uav_pos)
    f_rx = np.where(ob.rx_has, np.minimum(pos_err_std(ob.rx_P), p.e_cap) / p.e_cap, 1.0)
    f_loc = np.where(ob.loc_has, np.minimum(pos_err_std(ob.loc_P), p.e_cap) / p.e_cap, 1.0)
    gain = np.where(ob.loc_has, np.clip(f_rx[None, :] - f_loc, 0.0, None), 0.0)
    base = pl[:, None] * gain * h_persist / Nt
    resid = np.ones(Nt)
    slots = np.zeros(Nu, int)
    chosen = np.zeros((Nu, Nt), bool)
    msgs = []
    for _ in range(Nu * p.k_msg):
        v = base * resid[None, :]
        v[chosen] = -1.0
        v[slots >= p.k_msg, :] = -1.0
        i, j = np.unravel_index(np.argmax(v), v.shape)
        if v[i, j] <= p.lam_C:
            break
        msgs.append((int(i), int(j)))
        chosen[i, j] = True
        slots[i] += 1
        resid[j] *= (1.0 - pl[i])
    return msgs


def steer(pos, goal, speed, p: Params, obs_c, obs_r):
    """Velocity toward goal, rotating the heading to avoid entering obstacles."""
    d = goal - pos
    n = np.linalg.norm(d)
    if n < 1e-6:
        return np.zeros(2)
    sp = min(speed, n / p.dt)
    th0 = np.arctan2(d[1], d[0])
    for off in (0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0, 2.6, -2.6):
        v = sp * np.array([np.cos(th0 + off), np.sin(th0 + off)])
        nxt = pos + v * p.dt
        if all(np.linalg.norm(nxt - c) > r + 2.0 for c, r in zip(obs_c, obs_r)):
            return v
    return np.zeros(2)


class Base:
    privileged = False
    name = "base"

    def reset(self, st: Static):
        self.st = st
        self.p = st.params

    def comm(self, ob):
        return comm_greedy(ob, self.p)


class Hover(Base):
    name = "hover"

    def act(self, ob: Observation):
        return np.zeros((self.p.n_uav, 2)), self.comm(ob)


class RandomFlight(Base):
    name = "random"

    def reset(self, st):
        super().reset(st)
        self.rng = np.random.default_rng([st.seed, 77])
        self.head = self.rng.uniform(0, 2 * np.pi, self.p.n_uav)

    def act(self, ob):
        ch = self.rng.random(self.p.n_uav) < 0.1
        self.head = np.where(ch, self.rng.uniform(0, 2 * np.pi, self.p.n_uav), self.head)
        goal = ob.uav_pos + 100 * np.stack([np.cos(self.head), np.sin(self.head)], -1)
        out = goal.copy()
        for k in range(2):  # bounce on the borders
            bad = (out[:, k] < 0) | (out[:, k] > self.p.L)
            self.head[bad] = np.pi - self.head[bad] if k == 0 else -self.head[bad]
        goal = ob.uav_pos + 100 * np.stack([np.cos(self.head), np.sin(self.head)], -1)
        vel = np.stack([steer(ob.uav_pos[i], goal[i], self.p.v_max, self.p, self.st.obs_c, self.st.obs_r)
                        for i in range(self.p.n_uav)])
        return vel, self.comm(ob)


class Patrol(Base):
    """(a) Decoupled coverage: each UAV sweeps its vertical strip (boustrophedon)."""
    name = "patrol"

    def reset(self, st):
        super().reset(st)
        p = self.p
        w = p.L / p.n_uav
        spacing = min(w, 1.5 * p.fov)
        n_lanes = max(1, int(np.ceil(w / spacing)))
        m = min(p.fov * 0.5, 0.1 * p.L)
        self.wps = []
        for i in range(p.n_uav):
            xs = i * w + (np.arange(n_lanes) + 0.5) * (w / n_lanes)
            pts = []
            for k, x in enumerate(xs):
                ys = (m, p.L - m) if k % 2 == 0 else (p.L - m, m)
                pts += [(x, ys[0]), (x, ys[1])]
            pts = np.array(pts)
            loop = np.concatenate([pts, pts[::-1][1:-1]]) if len(pts) > 2 else pts
            loop = project_out(loop, st.obs_c, st.obs_r, p.L, margin=5.0)
            self.wps.append(loop)
        self.idx = np.zeros(p.n_uav, int)
        self.stuck = np.zeros(p.n_uav, int)

    def act(self, ob):
        p = self.p
        vel = np.zeros((p.n_uav, 2))
        for i in range(p.n_uav):
            wp = self.wps[i][self.idx[i] % len(self.wps[i])]
            if np.linalg.norm(wp - ob.uav_pos[i]) < p.v_max or self.stuck[i] > 150:
                self.idx[i] += 1
                self.stuck[i] = 0
                wp = self.wps[i][self.idx[i] % len(self.wps[i])]
            self.stuck[i] += 1
            vel[i] = steer(ob.uav_pos[i], wp, p.v_max, p, self.st.obs_c, self.st.obs_r)
        return vel, self.comm(ob)


# ------------------------------------------------------------------------ planner
class Planner(Base):
    """Receiver-belief-aware MPC over flight (re-planned every step).

    Candidates per UAV: go-to goals at full or half speed (8 headings far away, hover,
    the n_goal most valuable located targets' predicted positions, the grid-belief
    hotspot, the BS). Rollouts over H non-uniform macro-steps (default 1,2,2,3,3,4,5,6,8,10 s
    = 44 s look-ahead). The first velocity of the chosen candidate is executed.

    mode 'joint'  : objective = expected receiver tracking cost; a target's receiver error
                    resets (age 0) in macro-step tau with probability
                    u_j = 1 - prod_i [1 - avail_ij * deliver_i] per macro step, where
                    avail = detected in the step or holding undelivered info (store-and-
                    forward, value decaying with tau_hold), deliver = 1-(1-kcap*p_link)^len;
                    targets with a good estimate are predicted by the CV model (mean only);
                    unlocated targets are spread over a grid belief (negative information +
                    diffusion), searched with the same detection/link model.
    mode 'percep' : same, but p_link = 1 and the stale error is the fleet's best estimate
                    (link- and receiver-blind decoupled active sensing).
    mode 'priv'   : PRIVILEGED. True future target positions (all targets located),
                    stale error = actual error of the current receiver estimate extrapolated.
    Coordination: sequential best response over UAVs (2 passes), warm-started from the
    previous step's goal. Communication: the shared comm_greedy rule.
    """

    def __init__(self, mode="joint", steps=(1, 2, 2, 3, 3, 4, 5, 6, 8, 10), gamma=0.98, passes=2,
                 cell=80.0, sig_lost=50.0, n_goal=6, pred=None):
        assert mode in ("joint", "percep", "priv")
        self.mode = mode
        self.name = mode if pred is None else f"{mode}_{pred.name}"
        # C1: optional target predictor (predictors.py); None = the C0 CV extrapolation
        self.pred = pred
        self.privileged = mode == "priv" or bool(getattr(pred, "needs_future", False))
        self.steps = np.array(steps, int)
        self.H, self.gamma, self.passes = len(steps), gamma, passes
        self.tend = np.cumsum(self.steps)                      # sim steps ahead at macro ends
        self.cell, self.sig_lost, self.n_goal = cell, sig_lost, n_goal

    def reset(self, st):
        super().reset(st)
        if self.pred is not None:
            self.pred.reset(st)
        p = self.p
        ang = np.arange(8) * np.pi / 4
        self.dirs = np.stack([np.cos(ang), np.sin(ang)], -1)
        self.F, self.Q = cv_matrices(p)
        n = int(np.ceil(p.L / self.cell))
        g = (np.arange(n) + 0.5) * (p.L / n)
        gx, gy = np.meshgrid(g, g, indexing="ij")
        self.n = n
        self.cells = np.stack([gx.ravel(), gy.ravel()], -1)
        C = len(self.cells)
        inside = np.zeros(C, bool)
        for c, r in zip(st.obs_c, st.obs_r):
            inside |= np.linalg.norm(self.cells - c, axis=1) < r
        self.free = ~inside
        vis = np.zeros((C, C), bool)
        for a in range(0, C, 50):
            vis[a:a + 50] = los_clear(self.cells[a:a + 50, None, :], self.cells[None, :, :],
                                      st.obs_c, st.obs_r)
        self.vis = vis & self.free[None, :]
        self.w = self.free / self.free.sum()
        # fresh-error table (per sim step age): steady-state post-update covariance, then
        # `a` steps without update
        P = np.eye(4) * 100.0
        r2 = meas_sigma(p, p.fov / 2) ** 2
        for _ in range(100):
            P = self.F @ P @ self.F.T + self.Q
            S = P[:2, :2] + r2 * np.eye(2)
            K = P[:, :2] @ np.linalg.inv(S)
            P = P - K @ P[:2, :]
        fe = []
        Pa = P.copy()
        for a in range(int(self.tend[-1]) + 2):
            fe.append(min(pos_err_std(Pa), p.e_cap) / p.e_cap)
            Pa = self.F @ Pa @ self.F.T + self.Q
        fe = np.array(fe)
        self.fe0 = fe[0]
        # FE[h, h'] = fresh error at the end of macro step h after an update in macro step h'
        # (update assumed in the middle of macro step h')
        mid = self.tend - self.steps / 2.0
        FE = np.zeros((self.H, self.H))
        for h in range(self.H):
            for h2 in range(h + 1):
                FE[h, h2] = fe[int(round(self.tend[h] - mid[h2]))]
        self.FE = FE
        # stale-covariance propagation over each macro step
        self.Fm, self.Qm = [], []
        for s_ in self.steps:
            Fs = np.linalg.matrix_power(self.F, int(s_))
            Qs = np.zeros((4, 4))
            for _ in range(int(s_)):
                Qs = self.F @ Qs @ self.F.T + self.Q
            self.Fm.append(Fs)
            self.Qm.append(Qs)
        # discounted weight of each macro step = sum of gamma^t over its sim steps
        self.disc = np.array([sum(self.gamma ** t for t in range(int(a) - int(s_) + 1, int(a) + 1))
                              for a, s_ in zip(self.tend, self.steps)])
        self.beta = min(1.0, p.tgt_speed * p.dt / self.cell)
        # store-and-forward: undelivered local information loses value with time constant
        # tau_hold = age at which the fresh error reaches half the cap (inf for static targets)
        over = np.nonzero(fe >= 0.5)[0]
        self.tau_hold = float(over[0]) if len(over) else np.inf
        self.dec = np.exp(-self.steps / self.tau_hold)
        self.prev_goal = None

    # -- grid belief over unlocated targets (causal modes only)
    def _cell_index(self, pos):
        ij = np.clip((pos / (self.p.L / self.n)).astype(int), 0, self.n - 1)
        return ij[..., 0] * self.n + ij[..., 1]

    def _grid_pd(self, pos):
        """p_det from positions (...,2) to all cells -> (..., C)."""
        d = np.linalg.norm(pos[..., None, :] - self.cells, axis=-1)
        clear = self.vis[self._cell_index(pos)]
        return p_detect(self.p, d, clear)

    def _update_grid(self, uav_pos):
        miss = np.prod(1.0 - self._grid_pd(uav_pos), axis=0)
        w = self.w * miss
        W = w.reshape(self.n, self.n)
        Wp = np.pad(W, 1, mode="edge")
        blur = sum(Wp[1 + a:1 + a + self.n, 1 + b:1 + b + self.n] for a in (-1, 0, 1) for b in (-1, 0, 1)) / 9
        w = (1 - self.beta) * w + self.beta * blur.ravel()
        w = w * self.free
        w = w / max(w.sum(), 1e-12)
        self.w = 0.99 * w + 0.01 * self.free / self.free.sum()

    # -- candidates and rollouts
    def _candidates(self, ob, tgt, stale, located):
        p = self.p
        Nu = p.n_uav
        far = p.v_max * self.tend[-1] * 2
        goals, speeds = [], []
        val = stale[-1] * located                              # value of refreshing target j
        hot = self.cells[np.argmax(self.w)] if self.mode != "priv" else None
        mid = tgt[min(len(tgt) - 1, self.H // 2)]              # predicted positions mid-horizon
        for i in range(Nu):
            pos = ob.uav_pos[i]
            gi = [pos] + list(pos + self.dirs * far)
            si = [0.0] + [p.v_max] * 8
            gi += list(pos + self.dirs * far)
            si += [0.5 * p.v_max] * 8
            dist = np.linalg.norm(mid - pos, axis=1)
            score = val / (1.0 + dist / 300.0)
            for j in np.argsort(-score)[: self.n_goal]:
                gi.append(mid[j]); si.append(p.v_max)
            gi.append(hot if hot is not None else pos); si.append(p.v_max)
            gi.append(p.bs.copy()); si.append(p.v_max)
            if self.prev_goal is not None:
                gi.append(self.prev_goal[i][0]); si.append(self.prev_goal[i][1])
            else:
                gi.append(pos); si.append(0.0)
            goals.append(gi)
            speeds.append(si)
        return np.array(goals, float), np.array(speeds, float)   # (Nu,A,2), (Nu,A)

    def _rollouts(self, uav_pos, goals, speeds):
        p = self.p
        Nu, A = speeds.shape
        pos = np.repeat(uav_pos[:, None, :], A, 1)
        out = np.zeros((Nu, A, self.H, 2))
        first_v = None
        e = np.zeros((Nu, A))
        for h in range(self.H):
            for s in range(int(self.steps[h])):
                dvec = goals - pos
                dn = np.linalg.norm(dvec, axis=-1, keepdims=True)
                sp = np.minimum(speeds[..., None], dn / p.dt)
                v = np.where(dn > 1e-9, dvec / np.maximum(dn, 1e-9), 0.0) * sp
                if first_v is None:
                    first_v = v.copy()
                e += self.disc[h] / self.steps[h] * (sp[..., 0] / p.v_max) ** 2
                pos = move_uav(pos, v, p, self.st.obs_c, self.st.obs_r)
            out[:, :, h] = pos
        return out, first_v, e

    def act(self, ob_in):
        p = self.p
        if self.privileged:
            ob, fut = ob_in.obs, ob_in.future_tgt
        else:
            ob, fut = ob_in, None
        if self.mode != "priv":
            self._update_grid(ob.uav_pos)
        samples = None
        Nu, Nt, H = p.n_uav, p.n_tgt, self.H
        tau = self.tend                                         # sim steps ahead

        # ---- target predictions and stale errors (H, Nt)
        if self.mode == "priv":
            tgt = fut[np.minimum(tau, len(fut) - 1)]
            located = np.ones(Nt, bool)
            ext = ob.rx_m[None, :, :2] + tau[:, None, None] * p.dt * ob.rx_m[None, :, 2:]
            err = np.linalg.norm(ext - tgt, axis=-1)
            stale = np.where(ob.rx_has[None], np.minimum(err, p.e_cap) / p.e_cap, 1.0)
        else:
            rx_std = np.where(ob.rx_has, pos_err_std(ob.rx_P), np.inf)
            loc_std = np.where(ob.loc_has, pos_err_std(ob.loc_P), np.inf)
            all_std = np.concatenate([loc_std, rx_std[None]], 0)
            all_m = np.concatenate([ob.loc_m, ob.rx_m[None]], 0)
            best = np.argmin(all_std, 0)
            bstd = all_std[best, np.arange(Nt)]
            bm = all_m[best, np.arange(Nt)]
            located = bstd < self.sig_lost
            if self.pred is None:
                tgt = np.clip(bm[None, :, :2] + tau[:, None, None] * p.dt * bm[None, :, 2:], 0, p.L)
            else:
                bP = np.concatenate([ob.loc_P, ob.rx_P[None]], 0)[best, np.arange(Nt)]
                tgt, samples, located = self.pred.predict(ob, fut, bm, bP, located, tau)
            if self.mode == "joint":
                P0, has0 = ob.rx_P, ob.rx_has
            else:
                all_P = np.concatenate([ob.loc_P, ob.rx_P[None]], 0)
                P0, has0 = all_P[best, np.arange(Nt)], np.isfinite(bstd)
            stale = np.zeros((H, Nt))
            Pk = P0.copy()
            for h in range(H):
                Pk = self.Fm[h] @ Pk @ self.Fm[h].T + self.Qm[h]
                stale[h] = np.where(has0, np.minimum(pos_err_std(Pk), p.e_cap) / p.e_cap, 1.0)
        lost = ~located
        n_lost = int(lost.sum())

        goals, speeds = self._candidates(ob, tgt, stale, located)
        R, V0, E = self._rollouts(ob.uav_pos, goals, speeds)       # (Nu,A,H,2), (Nu,A,2), (Nu,A)
        A = speeds.shape[1]
        energy = p.lam_E * E / Nu
        if samples is None:
            d = np.linalg.norm(R[:, :, :, None, :] - tgt[None, None], axis=-1)   # (Nu,A,H,Nt)
            clear = los_clear(R[:, :, :, None, :], tgt[None, None], self.st.obs_c, self.st.obs_r)
            pdet = p_detect(p, d, clear) * located[None, None, None, :]
        else:  # C1-2/3: detection probability averaged over predicted samples (M,H,Nt,2)
            Sm = np.moveaxis(samples, 0, 2)                    # (H,Nt,M,2)
            d = np.linalg.norm(R[:, :, :, None, None, :] - Sm[None, None], axis=-1)
            clear = los_clear(R[:, :, :, None, None, :], Sm[None, None], self.st.obs_c, self.st.obs_r)
            pdet = p_detect(p, d, clear).mean(-1) * located[None, None, None, :]
        ncap = np.minimum(1.0, p.k_msg / np.maximum(pdet.sum(-1, keepdims=True), 1e-9))
        pl = np.ones(R.shape[:3]) if self.mode == "percep" else p_link(p, R)  # (Nu,A,H)
        Sh = self.steps[None, None, :, None]
        # per macro step: detection prob, delivery prob of a held track (kcap-limited);
        # store-and-forward: a UAV holding undelivered information can deliver it later
        DET = 1.0 - (1.0 - pdet) ** Sh                         # (Nu,A,H,Nt)
        DEL = 1.0 - (1.0 - pl[..., None] * ncap) ** Sh
        if self.mode == "percep":
            hold = np.zeros((Nu, 1, Nt))
        else:
            f_rx = np.where(ob.rx_has, np.minimum(pos_err_std(ob.rx_P), p.e_cap) / p.e_cap, 1.0)
            f_lc = np.where(ob.loc_has, np.minimum(pos_err_std(ob.loc_P), p.e_cap) / p.e_cap, 1.0)
            hold = ((f_lc < f_rx[None] - 0.05) & located[None]).astype(float)[:, None, :]
        U = np.zeros_like(DET)
        for h in range(H):
            avail = DET[:, :, h] + (1 - DET[:, :, h]) * hold
            U[:, :, h] = avail * DEL[:, :, h]
            hold = avail * (1 - DEL[:, :, h]) * self.dec[h]
        logU = np.log1p(-np.clip(U, 0.0, 1 - 1e-9))
        if n_lost > 0:
            # a newly found target is delivered at the best remaining link of the rollout,
            # discounted by the hold time constant
            Dm = 1.0 - (1.0 - pl) ** self.steps[None, None, :]          # (Nu,A,H)
            pl_eff = np.zeros_like(Dm)
            # terminal: after the horizon the UAV can fly back to the link's d50 contour
            if self.mode == "percep" or p.link_perfect:
                run = np.ones(Dm.shape[:2])
            else:
                d_end = np.linalg.norm(R[:, :, -1] - p.bs, axis=-1)
                t_ret = np.maximum(0.0, d_end - p.link_d50) / p.v_max
                run = 0.5 * p.link_pmax * np.exp(-t_ret / self.tau_hold)
            for h in range(H - 1, -1, -1):
                carry = run * (self.dec[h + 1] if h + 1 < H else 1.0)
                run = np.maximum(Dm[:, :, h], carry)
                pl_eff[:, :, h] = run
            G = np.clip(self._grid_pd(R) * pl_eff[..., None], 0.0, 1 - 1e-9)
            logG = Sh * np.log1p(-G)                           # (Nu,A,H,C)
            f_lost = stale[:, lost].mean(1)

        act = np.full(Nu, A - 1)                               # warm start: previous goal
        for _ in range(self.passes):
            for i in range(Nu):
                others = [k for k in range(Nu) if k != i]
                so = sum(logU[k, act[k]] for k in others) if others else 0.0
                uf = 1.0 - np.exp(so + logU[i])                # (A,H,Nt)
                # distribution of the macro step of the last fresh delivery (H = none yet)
                Pr = np.zeros((A, Nt, H + 1))
                Pr[..., H] = 1.0
                cost = np.zeros(A)
                for h in range(H):
                    u = uf[:, h, :]
                    Pr *= (1 - u)[..., None]
                    Pr[..., h] += u
                    c_loc = Pr[..., :H] @ self.FE[h] + Pr[..., H] * stale[h][None]
                    cost += self.disc[h] * (c_loc * located[None]).sum(1) / Nt
                if n_lost > 0:
                    sg = sum(logG[k, act[k]] for k in others) if others else 0.0
                    surv = np.exp(np.cumsum(sg + logG[i], axis=1)) @ self.w      # (A,H)
                    c_lost = n_lost * (surv * f_lost[None] + (1 - surv) * self.FE[1, 0]) / Nt
                    cost += c_lost @ self.disc
                act[i] = int(np.argmin(cost + energy[i]))
        ar = np.arange(Nu)
        self.prev_goal = [(goals[i, act[i]].copy(), float(speeds[i, act[i]])) for i in ar]
        return V0[ar, act].copy(), self.comm(ob)


def make(name):
    return {"hover": Hover, "random": RandomFlight, "patrol": Patrol,
            "percep": lambda: Planner("percep"), "joint": lambda: Planner("joint"),
            "priv": lambda: Planner("priv")}[name]()
