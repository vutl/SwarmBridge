"""Vectorised numpy Predator-Prey, IC3Net "easy" setting (A1-0 screen).

Matches github.com/IC3Net/IC3Net (predator_prey_env.py + README easy command), read 08/12:
- grid dim x dim (easy: 5), N predators (easy: 3), 1 stationary prey, vision 0 (README easy command);
- actions 0 UP, 1 RIGHT, 2 DOWN, 3 LEFT, 4 STAY; moves are clipped at the border;
- initial cells of all predators and the prey are distinct (sampled without replacement);
- mode "mixed" (IC3Net default): reward -0.05 per step for every predator not on the prey, 0 on the prey;
  a predator that has reached the prey is frozen there; the episode ends when all predators reached the prey
  or after max_steps (easy: 20).
- vision 0 observation = own cell only: one-hot of own position (dim*dim), prey-in-cell flag,
  other-predator-in-cell flag (IC3Net encodes the same cell content as a one-hot vocab with class counts).

Moving-prey variant (A1-1a, ours; IC3Net raises NotImplementedError for moving prey): with p_move > 0, after the
predators move the prey moves with probability p_move to a uniformly chosen neighbour (up/right/down/left, clipped
at the border); capture is checked after the predator move and again after the prey move. Prey moves are pre-drawn
from np.random.default_rng([seed, 4]) (CRN across methods). p_move = 0 is exactly the static IC3Net environment.

Seeding: every environment copy is reset from an integer episode seed (positions drawn from
np.random.default_rng([seed, 1])), so the same seed gives the same episode for every method (CRN).
"""
from __future__ import annotations

import numpy as np

MOVES = np.array([[-1, 0], [0, 1], [1, 0], [0, -1], [0, 0]], dtype=np.int64)  # (row, col)
N_ACTIONS = 5
STEP_PENALTY = -0.05
PREY_REWARD = 0.0


class PredPrey:
    def __init__(self, n_envs: int, n_agents: int = 3, dim: int = 5, max_steps: int = 20, p_move: float = 0.0):
        self.E, self.N, self.dim, self.T = n_envs, n_agents, dim, max_steps
        self.p_move = p_move
        self.prey_moves = np.full((n_envs, max_steps), 4, np.int64)   # pre-drawn prey action per step
        self.obs_dim = dim * dim + 2
        self.pos = np.zeros((n_envs, n_agents, 2), np.int64)
        self.prey = np.zeros((n_envs, 2), np.int64)
        self.reached = np.zeros((n_envs, n_agents), bool)
        self.done = np.zeros(n_envs, bool)
        self.t = 0
        self.ep_len = np.zeros(n_envs, np.int64)

    def reset(self, seeds) -> np.ndarray:
        seeds = np.asarray(seeds, np.int64)
        assert seeds.shape == (self.E,)
        cells = self.dim * self.dim
        for e, s in enumerate(seeds):
            rng = np.random.default_rng([int(s), 1])
            idx = rng.choice(cells, self.N + 1, replace=False)
            self.pos[e] = np.stack([idx[:self.N] // self.dim, idx[:self.N] % self.dim], 1)
            self.prey[e] = (idx[self.N] // self.dim, idx[self.N] % self.dim)
            if self.p_move > 0:
                g = np.random.default_rng([int(s), 4])
                u = g.random(self.T)
                d = g.integers(0, 4, self.T)
                self.prey_moves[e] = np.where(u < self.p_move, d, 4)
        self.reached[:] = False
        self.done[:] = False
        self.t = 0
        self.ep_len[:] = self.T
        return self.obs()

    def obs(self) -> np.ndarray:
        """(E, N, obs_dim) float32: own-cell content only (vision 0)."""
        E, N, d = self.E, self.N, self.dim
        o = np.zeros((E, N, self.obs_dim), np.float32)
        lin = self.pos[..., 0] * d + self.pos[..., 1]
        o[np.arange(E)[:, None], np.arange(N)[None, :], lin] = 1.0
        o[..., d * d] = self.on_prey()
        same = (lin[:, :, None] == lin[:, None, :]).sum(-1) > 1
        o[..., d * d + 1] = same
        return o

    def on_prey(self) -> np.ndarray:
        return np.all(self.pos == self.prey[:, None, :], axis=-1)

    def step(self, actions: np.ndarray):
        """actions (E, N) int. Returns obs, reward (E, N), alive_before (E,) (env was running for this step)."""
        alive = ~self.done
        move = MOVES[actions]
        frozen = self.reached | self.done[:, None]
        newpos = np.clip(self.pos + move, 0, self.dim - 1)
        self.pos = np.where(frozen[..., None], self.pos, newpos)
        onp = self.on_prey()
        self.reached |= onp & alive[:, None]
        if self.p_move > 0:
            pm = MOVES[self.prey_moves[:, self.t]]
            newprey = np.clip(self.prey + pm, 0, self.dim - 1)
            self.prey = np.where(alive[:, None], newprey, self.prey)
            onp = self.on_prey()
            self.reached |= onp & alive[:, None]
        r = np.where(self.reached, PREY_REWARD, STEP_PENALTY).astype(np.float32)
        r[~alive] = 0.0
        self.t += 1
        fin = alive & self.reached.all(1)
        self.ep_len[fin] = self.t
        self.done |= fin
        if self.t >= self.T:
            self.done[:] = True
        return self.obs(), r, alive
