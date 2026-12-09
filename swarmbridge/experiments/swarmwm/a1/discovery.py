"""Discovery-lite: our numpy reimplementation of the VMAS "discovery" scenario (A1-1b).

Not VMAS: nothing from VMAS is installed or executed. Parameters and rules were read as text from
github.com/proroklab/VectorizedMultiAgentSimulator @ 9658bc56 (2026-05-19):
  vmas/scenarios/discovery.py (scenario), vmas/simulator/core.py (World physics, ray casting),
  vmas/simulator/utils.py (constants, spawning), vmas/simulator/environment/environment.py (actions);
and the BenchMARL task config benchmarl/conf/task/vmas/discovery.yaml @ 65d649d8 (max_steps 100, shared_reward).
See a1-1-screen.md for the parameter table with line numbers.

Rules implemented:
- [-1, 1]^2 arena (x/y_semidim 1, positions clamped); 5 agents, 7 targets, radius 0.05 each; spawn uniform with
  min distance 0.2 between all entities.
- Holonomic point-mass agents (mass 1): discrete actions 0 stay, 1 -x, 2 +x, 3 -y, 4 +y with force magnitude
  u_range = 1; World dt 0.1 with 2 substeps; drag 0.25 applied once per step (substep 0); semi-implicit Euler.
- Collisions agent-agent and agent-target (targets immovable): VMAS soft-penetration force
  F = 500 * k * log(1 + exp((d_min - d) / k)) along the centre line, k = contact margin 1e-3, only when d < d_min.
- Target lidar: 15 rays, angles linspace(0, 2 pi, 16)[:15], range 0.35; distance to the first target sphere hit
  in front of the agent, else 0.35. Agents do not see each other (use_agent_lidar False).
- Observation = [pos (2), vel (2), lidar (15)] = 19 dims.
- Covering: a target is covered when >= 2 agents are within 0.25 of it. Agent reward = number of covered targets it
  is within 0.25 of (covering_rew_coeff 1). shared_reward=True: every agent gets sum(agent rewards) / 2 (if > 0).
  Collision penalty 0 and time penalty 0 (defaults).
- Covered targets respawn at a random free position (>= 0.2 from agents and other targets). Episodes end only at
  max_steps (with targets_respawn=True, VMAS done() never fires).
Randomness: initial layout from np.random.default_rng([seed, 1]); respawn candidates from a per-episode
generator default_rng([seed, 5]) consumed in order (trajectory-dependent, so not identical across methods).
"""
from __future__ import annotations

import numpy as np

ACTIONS = np.array([[0.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]], np.float32)


class DiscoveryLite:
    n_actions = 5

    def __init__(self, n_envs, n_agents=5, n_targets=7, max_steps=100, lidar_range=0.35, covering_range=0.25,
                 agents_per_target=2, shared_reward=True, n_rays=15, semidim=1.0, min_dist=0.2, radius=0.05,
                 dt=0.1, substeps=2, drag=0.25, collision_force=500.0, contact_margin=1e-3, u_range=1.0,
                 mass=1.0):
        self.E, self.N, self.M, self.T = n_envs, n_agents, n_targets, max_steps
        self.lidar_range, self.cov_range, self.k_cov = lidar_range, covering_range, agents_per_target
        self.shared = shared_reward
        self.semidim, self.min_dist, self.radius = semidim, min_dist, radius
        self.dt, self.substeps, self.drag = dt, substeps, drag
        self.cf, self.km, self.u_range, self.mass = collision_force, contact_margin, u_range, mass
        ang = np.linspace(0, 2 * np.pi, n_rays + 1)[:n_rays]
        self.rays = np.stack([np.cos(ang), np.sin(ang)], 1)          # (R, 2)
        self.obs_dim = 4 + n_rays
        self.pos = np.zeros((n_envs, n_agents, 2))
        self.vel = np.zeros((n_envs, n_agents, 2))
        self.tgt = np.zeros((n_envs, n_targets, 2))
        self.done = np.zeros(n_envs, bool)
        self.reached = np.zeros((n_envs, n_agents), bool)           # API compatibility: no per-agent termination
        self.ep_len = np.full(n_envs, max_steps)
        self.covered_count = np.zeros(n_envs)
        self.t = 0
        self._gens = []

    # ------------------------------------------------------------------ spawning
    def _free_pos(self, g, occupied):
        while True:
            p = g.uniform(-self.semidim, self.semidim, 2)
            if occupied.shape[0] == 0 or np.min(np.linalg.norm(occupied - p, axis=1)) >= self.min_dist:
                return p

    def reset(self, seeds):
        seeds = np.asarray(seeds, np.int64)
        assert seeds.shape == (self.E,)
        self._gens = []
        for e, s in enumerate(seeds):
            g = np.random.default_rng([int(s), 1])
            occ = np.zeros((0, 2))
            for m in range(self.M):                                   # targets first, then agents (as VMAS)
                p = self._free_pos(g, occ)
                self.tgt[e, m] = p
                occ = np.vstack([occ, p])
            for i in range(self.N):
                p = self._free_pos(g, occ)
                self.pos[e, i] = p
                occ = np.vstack([occ, p])
            self._gens.append(np.random.default_rng([int(s), 5]))
        self.vel[:] = 0
        self.done[:] = False
        self.t = 0
        self.covered_count[:] = 0
        return self.obs()

    # ------------------------------------------------------------------ sensing
    def lidar(self):
        r = self.tgt[:, None, :, :] - self.pos[:, :, None, :]          # (E, N, M, 2)
        tc = np.einsum("enmd,rd->enmr", r, self.rays)                  # projection on each ray
        d2 = (r ** 2).sum(-1)[..., None] - tc ** 2
        R2 = self.radius ** 2
        hit = (d2 < R2) & (tc > 0)
        dist = np.where(hit, tc - np.sqrt(np.clip(R2 - d2, 1e-16, None)), self.lidar_range)
        return np.minimum(dist.min(2), self.lidar_range)                # (E, N, R)

    def obs(self):
        return np.concatenate([self.pos, self.vel, self.lidar()], -1).astype(np.float32)

    # ------------------------------------------------------------------ physics
    def _collision_forces(self):
        E, N, M = self.E, self.N, self.M
        allp = np.concatenate([self.pos, self.tgt], 1)                  # (E, N+M, 2)
        delta = self.pos[:, :, None, :] - allp[:, None, :, :]          # (E, N, N+M, 2) force on agent i from j
        d = np.linalg.norm(delta, axis=-1)
        dmin = 2 * self.radius
        x = (dmin - d) / self.km
        pen = np.logaddexp(0.0, x) * self.km
        f = self.cf * delta / np.where(d > 0, d, 1e-8)[..., None] * pen[..., None]
        valid = (d >= 1e-6) & (d <= dmin)
        idx = np.arange(N)
        valid[:, idx, idx] = False
        f = np.where(valid[..., None], f, 0.0)
        return f.sum(2)

    def step(self, actions):
        alive = ~self.done
        force = ACTIONS[actions] * self.u_range                         # (E, N, 2)
        sub = self.dt / self.substeps
        for s in range(self.substeps):
            F = force + self._collision_forces()
            if s == 0:
                self.vel = self.vel * (1 - self.drag)
            self.vel = self.vel + F / self.mass * sub
            newpos = np.clip(self.pos + self.vel * sub, -self.semidim, self.semidim)
            self.pos = np.where(alive[:, None, None], newpos, self.pos)
        self.vel = np.where(alive[:, None, None], self.vel, 0.0)
        # covering reward
        dist = np.linalg.norm(self.pos[:, :, None, :] - self.tgt[:, None, :, :], axis=-1)   # (E, N, M)
        within = dist < self.cov_range
        covered = within.sum(1) >= self.k_cov                                              # (E, M)
        r_ag = (within & covered[:, None, :]).sum(-1).astype(np.float32)                  # (E, N)
        if self.shared:
            sh = r_ag.sum(1)
            sh = np.where(sh != 0, sh / 2, 0.0)
            r = np.repeat(sh[:, None], self.N, 1).astype(np.float32)
        else:
            r = r_ag
        r[~alive] = 0.0
        self.covered_count += np.where(alive, covered.sum(1), 0)
        # respawn covered targets (sequentially, as VMAS: each avoids agents and the other targets)
        for e in np.nonzero(alive & covered.any(1))[0]:
            for m in np.nonzero(covered[e])[0]:
                others = np.delete(self.tgt[e], m, axis=0)
                self.tgt[e, m] = self._free_pos(self._gens[e], np.vstack([self.pos[e], others]))
        self.t += 1
        if self.t >= self.T:
            self.done[:] = True
        return self.obs(), r, alive
