"""Recurrent IPPO agents for the A1-0 screen (CPU, torch).

Methods (parameters shared across agents, agent-ID one-hot input, GRU, decentralised value head = IPPO):
- nocomm : IPPO-GRU, no messages.
- obsshare: message = own vision-0 observation at creation step (7 bits: 5-bit cell index + prey flag +
            other-predator flag), decoded exactly at the receiver; per-teammate slot with hold + age + receipt age.
- learned : CommNet-style learned communication, our reimplementation: message = B-bit binary code
            (sign with straight-through tanh gradient) from the sender's GRU state; per-teammate slots
            (hold + age + receipt age) instead of CommNet's mean; gradients flow through the link into the
            sender (end-to-end, as in CommNet/IC3Net). Default B = 7 = obsshare payload (equal bits).
- refc    : REF-C, centralised-information reference: every agent sees the joint current observation
            (no link, lag 0); decentralised action heads. Reference only, never a baseline.

The link enters only through the pre-computed causal schedule (channel.schedule): held_s, conf_s.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from predprey import PredPrey, N_ACTIONS
from channel import REGIMES, draw_traces, schedule, ledger

OBS_BITS = 7  # 5-bit cell index (25 cells) + prey flag + other-predator flag


def obs_to_bits(obs: np.ndarray, dim: int = 5) -> np.ndarray:
    cells = dim * dim
    idx = obs[..., :cells].argmax(-1)
    bits = [(idx >> b) & 1 for b in range(5)]
    return np.stack(bits + [obs[..., cells].astype(np.int64), obs[..., cells + 1].astype(np.int64)], -1)


def bits_to_obs(bits: np.ndarray, dim: int = 5) -> np.ndarray:
    cells = dim * dim
    idx = sum(bits[..., b].astype(np.int64) << b for b in range(5))
    o = np.zeros(bits.shape[:-1] + (cells + 2,), np.float32)
    np.put_along_axis(o, idx[..., None], 1.0, -1)
    o[..., cells] = bits[..., 5]
    o[..., cells + 1] = bits[..., 6]
    return o


class STSign(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        y = torch.tanh(x)
        ctx.save_for_backward(y)
        return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))

    @staticmethod
    def backward(ctx, g):
        (y,) = ctx.saved_tensors
        return g * (1 - y * y)


class Agent(nn.Module):
    def __init__(self, method: str, N: int, obs_dim: int, B: int = 7, hid: int = 64):
        super().__init__()
        self.method, self.N, self.obs_dim, self.B, self.hid = method, N, obs_dim, B, hid
        if method == "nocomm":
            slot = 0
        elif method == "obsshare":
            slot = obs_dim + 4
        elif method == "learned":
            slot = B + 4
        elif method == "refc":
            slot = obs_dim
        else:
            raise ValueError(method)
        self.slot = slot
        in_dim = obs_dim + N + N_ACTIONS + (N - 1) * slot
        self.enc = nn.Sequential(nn.Linear(in_dim, hid), nn.ReLU())
        self.gru = nn.GRUCell(hid, hid)
        self.pi = nn.Linear(hid, N_ACTIONS)
        self.v = nn.Linear(hid, 1)
        if method == "learned":
            self.msg = nn.Linear(hid, B)
        # teammate slot order for receiver i: (i+1)%N, (i+2)%N, ...
        self.register_buffer("slot_j", torch.tensor([[(i + k) % N for k in range(1, N)] for i in range(N)]))

    @property
    def payload_bits(self) -> int:
        return {"nocomm": 0, "obsshare": OBS_BITS, "learned": self.B, "refc": 0}[self.method]

    @property
    def uses_link(self) -> bool:
        return self.method in ("obsshare", "learned")

    def inbox(self, t, obs_t, msg_hist, held, conf):
        """Message features at decision step t. obs_t (E,N,D); msg_hist list of (E,N,P) tensors for steps < t;
        held/conf (E,T,N,N) LongTensors. Returns (E,N,(N-1)*slot)."""
        E, N = obs_t.shape[0], self.N
        if self.method == "nocomm":
            return obs_t.new_zeros(E, N, 0)
        sj = self.slot_j                                     # (N, N-1)
        ii = torch.arange(N)[:, None].expand(N, N - 1)
        if self.method == "refc":
            return obs_t[:, sj].reshape(E, N, -1)            # teammates' current obs (privileged)
        T = held.shape[1]
        h_s = held[:, t][:, ii, sj]                          # (E, N, N-1)
        c_s = conf[:, t][:, ii, sj]
        has = (h_s >= 0).float()
        if t > 0 and len(msg_hist) > 0:
            M = torch.stack(msg_hist, 1)                     # (E, t, N, P)
            e_idx = torch.arange(E)[:, None, None].expand_as(h_s)
            j_idx = sj[None].expand_as(h_s)
            pay = M[e_idx, h_s.clamp(min=0), j_idx] * has[..., None]
        else:
            pay = obs_t.new_zeros(E, N, N - 1, msg_hist[0].shape[-1] if msg_hist else self._pdim())
        age = torch.where(h_s >= 0, (t - h_s).float() / T, torch.ones_like(has))
        has_c = (c_s >= 0).float()
        age_c = torch.where(c_s >= 0, (t - c_s).float() / T, torch.ones_like(has))
        feat = torch.cat([pay, has[..., None], age[..., None], has_c[..., None], age_c[..., None]], -1)
        return feat.reshape(E, N, -1)

    def _pdim(self):
        return self.obs_dim if self.method == "obsshare" else self.B

    def step(self, h, obs_t, prev_a, inbox):
        E, N = obs_t.shape[:2]
        aid = torch.eye(N).expand(E, N, N)
        pa = F.one_hot(prev_a, N_ACTIONS).float() if prev_a is not None else obs_t.new_zeros(E, N, N_ACTIONS)
        x = torch.cat([obs_t, aid, pa, inbox], -1).reshape(E * N, -1)
        h = self.gru(self.enc(x), h.reshape(E * N, -1)).reshape(E, N, -1)
        logits = self.pi(h)
        v = self.v(h).squeeze(-1)
        if self.method == "learned":
            m = STSign.apply(self.msg(h))
        elif self.method == "obsshare":
            m = obs_t                                          # == bits_to_obs(obs_to_bits(obs)) exactly
        else:
            m = None
        return h, logits, v, m

    def unroll(self, obs, acts, held, conf):
        """Recompute a whole batch of episodes (for PPO). obs (E,T,N,D), acts (E,T,N)."""
        E, T, N, _ = obs.shape
        h = obs.new_zeros(E, N, self.hid)
        msgs, L, V = [], [], []
        for t in range(T):
            inb = self.inbox(t, obs[:, t], msgs, held, conf)
            h, lg, v, m = self.step(h, obs[:, t], acts[:, t - 1] if t > 0 else None, inb)
            L.append(lg)
            V.append(v)
            if m is not None:
                msgs.append(m)
        return torch.stack(L, 1), torch.stack(V, 1)


def rollout(agent: Agent, regime_name: str, seeds, n_agents=3, dim=5, max_steps=20, greedy=False,
            gen: torch.Generator | None = None, random_policy=False):
    """Play one episode per seed (vectorised). Returns a dict of numpy arrays (and the traces)."""
    E = len(seeds)
    env = PredPrey(E, n_agents, dim, max_steps)
    obs = env.reset(seeds)
    T, N = max_steps, n_agents
    regime = REGIMES[regime_name]
    uses_link = agent is not None and agent.uses_link
    if uses_link:
        ok, _ = draw_traces(regime, seeds, T, N)
        held, conf = schedule(ok, lag=regime.lag if regime.kind != "none" else 1)
    else:
        ok = np.zeros((E, T, N, N), bool)
        held = np.full((E, T, N, N), -1, np.int64)
        conf = held.copy()
    held_t, conf_t = torch.from_numpy(held), torch.from_numpy(conf)
    O = np.zeros((E, T, N, env.obs_dim), np.float32)
    A = np.zeros((E, T, N), np.int64)
    LP = np.zeros((E, T, N), np.float32)
    V = np.zeros((E, T, N), np.float32)
    R = np.zeros((E, T, N), np.float32)
    ACT = np.zeros((E, T, N), bool)   # agent decision matters (env running, agent not yet on prey)
    msgs = []
    h = torch.zeros(E, N, agent.hid) if agent is not None else None
    prev = None
    with torch.no_grad():
        for t in range(T):
            O[:, t] = obs
            ACT[:, t] = (~env.done)[:, None] & ~env.reached
            if random_policy:
                a = np.random.default_rng([int(seeds[0]), t, 99]).integers(0, N_ACTIONS, (E, N))
            else:
                ot = torch.from_numpy(obs)
                inb = agent.inbox(t, ot, msgs, held_t, conf_t)
                h, lg, v, m = agent.step(h, ot, prev, inb)
                if m is not None:
                    msgs.append(m)
                dist = torch.distributions.Categorical(logits=lg)
                at = lg.argmax(-1) if greedy else dist.sample() if gen is None else \
                    torch.multinomial(F.softmax(lg, -1).reshape(E * N, -1), 1, generator=gen).reshape(E, N)
                LP[:, t] = dist.log_prob(at).numpy()
                V[:, t] = v.numpy()
                a = at.numpy()
                prev = at
            A[:, t] = a
            obs, r, alive = env.step(a)
            R[:, t] = r
    return dict(obs=O, act=A, logp=LP, val=V, rew=R, active=ACT, ok=ok, held=held, conf=conf,
                ep_len=env.ep_len.copy(), success=env.reached.all(1).copy())


def episode_metrics(ro, agent: Agent | None):
    ret = ro["rew"].sum(1).mean(-1)                 # mean per-agent return per episode
    out = dict(ret=ret, ep_len=ro["ep_len"].astype(float), success=ro["success"].astype(float))
    if agent is not None and agent.uses_link:
        L = ledger(ro["ok"], ro["ep_len"], agent.payload_bits)
        held = ro["held"]
        E, T, N, _ = held.shape
        t_idx = np.arange(T)[None, :, None, None]
        alive = t_idx < ro["ep_len"][:, None, None, None]
        off = ~np.eye(N, dtype=bool)[None, None]
        m = alive & off & (held >= 0)
        ages = (t_idx - held)[m]
        out["bits_total_per_agent_step"] = L.total_bits / L.agent_steps
        out["bits_payload_per_agent_step"] = L.payload_bits / L.agent_steps
        out["bits_header_per_agent_step"] = L.header_bits / L.agent_steps
        out["delivered_frac"] = L.pairs_delivered / max(1, int(np.clip(ro["ep_len"] - 1, 0, None).sum()) * N * (N - 1))
        out["age_mean"] = float(ages.mean()) if ages.size else float("nan")
        out["age_p90"] = float(np.percentile(ages, 90)) if ages.size else float("nan")
        out["held_frac"] = float(m.sum() / max(1, (alive & off).sum()))
    else:
        out["bits_total_per_agent_step"] = 0.0
    return out


def gae(rew, val, active, gamma=0.99, lam=0.95):
    """Per-agent GAE. An agent's trajectory ends when it becomes inactive (reached prey or episode over)."""
    E, T, N = rew.shape
    adv = np.zeros_like(rew)
    last = np.zeros((E, N), np.float32)
    for t in reversed(range(T)):
        nxt_v = val[:, t + 1] * active[:, t + 1] if t + 1 < T else np.zeros((E, N), np.float32)
        nxt_act = active[:, t + 1] if t + 1 < T else np.zeros((E, N), bool)
        delta = rew[:, t] + gamma * nxt_v - val[:, t]
        last = delta + gamma * lam * nxt_act * last
        adv[:, t] = last * active[:, t]
    return adv, adv + val


class PPO:
    def __init__(self, agent: Agent, lr=7e-4, clip=0.2, epochs=4, n_mb=4, ent=0.01, vcoef=0.5, max_grad=0.5):
        self.agent, self.clip, self.epochs, self.n_mb = agent, clip, epochs, n_mb
        self.ent, self.vcoef, self.max_grad = ent, vcoef, max_grad
        self.opt = torch.optim.Adam(agent.parameters(), lr=lr)

    def update(self, ro):
        adv, ret = gae(ro["rew"], ro["val"], ro["active"])
        E = adv.shape[0]
        T = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt)  # noqa: E731
        obs, act, lp0 = T(ro["obs"]), T(ro["act"], torch.long), T(ro["logp"])
        adv_t, ret_t, msk = T(adv), T(ret), T(ro["active"])
        held, conf = T(ro["held"], torch.long), T(ro["conf"], torch.long)
        stats = []
        for _ in range(self.epochs):
            perm = np.random.permutation(E)
            for mb in np.array_split(perm, self.n_mb):
                mb = torch.as_tensor(mb)
                lg, v = self.agent.unroll(obs[mb], act[mb], held[mb], conf[mb])
                dist = torch.distributions.Categorical(logits=lg)
                lp = dist.log_prob(act[mb])
                m = msk[mb]
                n = m.sum().clamp(min=1)
                a = adv_t[mb]
                am = (a * m).sum() / n
                asd = (((a - am) ** 2) * m).sum().div(n).sqrt() + 1e-8
                a = (a - am) / asd
                ratio = torch.exp(lp - lp0[mb])
                pl = -(torch.min(ratio * a, ratio.clamp(1 - self.clip, 1 + self.clip) * a) * m).sum() / n
                vl = (((v - ret_t[mb]) ** 2) * m).sum() / n
                en = (dist.entropy() * m).sum() / n
                loss = pl + self.vcoef * vl - self.ent * en
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.agent.parameters(), self.max_grad)
                self.opt.step()
                stats.append((pl.item(), vl.item(), en.item()))
        return np.mean(stats, 0)
