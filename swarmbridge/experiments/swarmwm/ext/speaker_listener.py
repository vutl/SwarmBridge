"""In-house numpy reimplementation of the MPE `simple_speaker_listener` task + a documented communication layer.

No third-party code is installed or executed. Parameters were read as TEXT (summaries by the fetch tool, not
executed) from PettingZoo 1.24.3 source:
  https://raw.githubusercontent.com/Farama-Foundation/PettingZoo/1.24.3/pettingzoo/mpe/simple_speaker_listener/simple_speaker_listener.py
  https://raw.githubusercontent.com/Farama-Foundation/PettingZoo/1.24.3/pettingzoo/mpe/_mpe_utils/core.py
  https://raw.githubusercontent.com/Farama-Foundation/PettingZoo/1.24.3/pettingzoo/mpe/_mpe_utils/simple_env.py
(the docs page pettingzoo.farama.org/environments/mpe/simple_speaker_listener and the `master` raw paths returned
404 at the time of reading.)

PARITY NOTES (V = verified against the source text, C = corrected vs. plan, D = our deliberate difference)
 V  25 steps (max_cycles=25); discrete actions by default; speaker Discrete(3) comm, listener Discrete(5).
 V  dim_c=3, 3 landmarks, speaker immovable+silent=False, listener silent+movable.
 V  positions of agents and landmarks uniform in [-1,1]^2, zero velocity, zero comm at reset; goal landmark uniform.
 V  damping 0.25, dt 0.1, sensitivity 5.0 (discrete action -> force u in {-1,0,1} per axis, times 5.0), mass 1.0,
    max_speed None (no clipping), no u_noise/c_noise, no collisions between these entities.
 C  Integration ORDER: PettingZoo does p <- p + v*dt FIRST (old velocity), then v <- v*(1-damping) + F/m*dt.
    The plan wrote the velocity update first; we follow the source.
 V  Discrete move mapping: 0 no-op, 1 -x, 2 +x, 3 -y, 4 +y.
 V  Speaker obs = goal landmark colour (3); listener obs = [own vel (2), landmark positions relative to itself (6),
    speaker comm (3)]. The speaker's comm vector (one-hot of its action) is set in world.step AFTER integration, so
    a symbol sent at step t is first visible in the listener's observation at step t+1. Reward is computed after
    the world step: r_t = -||p_listener(t+1) - p_goal||^2, shared; return = sum over 25 steps.
 D  The listener observation is represented as a held symbol in {-1 (nothing yet), 0,1,2} instead of the 3-d one-hot
    (zero vector == -1). Landmark colours are implicit: symbol k means "goal is landmark k" (identity code).
 D  Speaker position (unused in the task) is not simulated; RNG streams differ from PettingZoo (numpy default_rng),
    so episodes are not bit-identical to PettingZoo seeds; only the distribution matches.
 D  Original PettingZoo speaker emits a symbol every step (no SKIP). Here SKIP exists; original task = always-send,
    B=inf, no loss, d=0. In PettingZoo an unsent comm vector is the last action; with SEND-every-step this equals ours.

COMMUNICATION LAYER (plan section 4)
 Time: steps t=0..T-1. At step t the speaker sees goal_t and acts (SKIP=-1 or SEND symbol); a packet sent at t with
 delay d is visible to the listener at steps s >= t+1+d (d=0 reproduces the MPE timing). Listener holds the packet
 with the largest (arrival, send time) among arrived ones; -1 before any.  Loss: forward link draw ok_f[t]
 (sender=speaker, receiver=listener) from a1/channel.draw_trace(regime, seed, T+4, N=2) (same function and CRN
 streams as PRef; ok[:,0,1] forward, ok[:,1,0] reverse -> independent entries, GE states independent).
 Budget: at most B sends per episode counted at send time (lost ones count); SEND with no budget left becomes SKIP.
 ACK: the listener acks every packet it receives; the ack is sent at the arrival step a, survives with reverse
 draw ok_r[a], and reaches the speaker at step a+1 (identifies the packet by send time, as a sequence number would).
 The speaker sees only its own sends, the ACKs (known at step s iff ack arrival <= s), the goal, t, budget left.
 Dynamic goal: for t>=1 goal_t is redrawn uniformly (may repeat) with prob h (stream seed,5); h=0 is the original.
 Goal_t is used both for the decision and for the reward after step t.
 Bits: BITS_PAYLOAD=2 per symbol; HEADER_BITS per send reported separately; ACK_BITS per ACK reported separately.
 Uniform delay uses stream (seed,4) per send step.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Callable

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "a1"))
import channel as CH  # noqa: E402

DT, DAMPING, SENS, MASS = 0.1, 0.25, 5.0, 1.0
T_DEFAULT = 25
N_SYM = 3
SKIP = -1
BITS_PAYLOAD = 2            # ceil(log2 3)
HEADER_BITS = 6             # == channel.header_bits(2) = SEQ_BITS(4) + ceil(log2 2)(1) + W*(2-1)(1); counted separately
ACK_BITS = CH.SEQ_BITS      # an ack carries the 4-bit sequence number
MOVES = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]], float)
TAIL = 4                    # extra trace steps for arrivals beyond T


@dataclass(frozen=True)
class Cfg:
    T: int = T_DEFAULT
    B: float = np.inf
    loss: object = "R1"      # REGIMES name ("R1" ideal, "R3" iid .3, "R5b4" GE), a float p (iid), or channel.Regime
    delay: object = 0        # int d, or "u" (uniform {0,1,2}) , or ("u", dmax)
    h: float = 0.0
    use_channel: bool = True # False: plain no-channel MPE loop (reference implementation, always-send)

    def regime(self):
        if isinstance(self.loss, CH.Regime):
            return self.loss
        if isinstance(self.loss, str):
            return CH.REGIMES[self.loss]
        p = float(self.loss)
        return CH.Regime(f"iid{p}", "ideal" if p == 0 else "iid", p=p)

    def dmax(self):
        if self.delay == "u":
            return 2
        if isinstance(self.delay, tuple):
            return int(self.delay[1])
        return int(self.delay)

    def loss_p(self):
        r = self.regime()
        return {"none": 1.0, "ideal": 0.0, "iid": r.p, "ge": r.mean_loss}[r.kind]


# ------------------------------------------------------------------ world
def _episode_draws(seed: int, T: int):
    g = np.random.default_rng([int(seed), 1])
    lm = g.uniform(-1, 1, (3, 2))
    lp = g.uniform(-1, 1, 2)
    goal0 = int(g.integers(0, 3))
    gh = np.random.default_rng([int(seed), 5])
    redraw = gh.random(T)
    newgoal = gh.integers(0, 3, T)
    return lm, lp, goal0, redraw, newgoal


def physics(p, v, move):
    """PettingZoo order: p += v*dt (old v), then v = v*(1-damping) + F/m*dt. move (E,) in 0..4."""
    F = MOVES[move] * SENS
    p = p + v * DT
    v = v * (1 - DAMPING) + F / MASS * DT
    return p, v


def listener_greedy(held, lm, p, v, deadband=0.1):
    """Scripted discrete controller: aim at held landmark using the terminal position p + v*dt/damping
    (sum of future drift, = 0.4 v); pick axis of largest error; no-op inside deadband or if nothing held."""
    E = len(held)
    tgt = lm[np.arange(E), np.clip(held, 0, 2)]
    d = tgt - (p + v * DT / DAMPING)
    ax = np.argmax(np.abs(d), 1)
    dd = d[np.arange(E), ax]
    mv = np.where(ax == 0, np.where(dd < 0, 1, 2), np.where(dd < 0, 3, 4))
    return np.where((np.abs(dd) < deadband) | (held < 0), 0, mv)


# ------------------------------------------------------------------ speaker policies
class Always:
    name = "always"
    def __call__(self, o): return o["goal"].copy()

class Never:
    name = "never"
    def __call__(self, o): return np.full(len(o["goal"]), SKIP)

class Periodic:
    def __init__(self, P): self.P = P; self.name = f"periodic{P}"
    def __call__(self, o): return o["goal"] if o["t"] % self.P == 0 else np.full(len(o["goal"]), SKIP)

class SendOnChange:
    """Send when the goal differs from the last ACKed symbol and (goal changed since last send, or the last send has
    been unacked for >= timeout steps -> ACK-based retransmission)."""
    def __init__(self, timeout=3): self.timeout = timeout; self.name = f"onchange{timeout}"
    def __call__(self, o):
        sent, ack, t, g = o["sent"], o["acked"], o["t"], o["goal"]
        E = len(g)
        ts = np.arange(sent.shape[1])[None, :]
        a_mask = ack & (sent >= 0) & (ts < t)
        la = np.where(a_mask.any(1), np.argmax(np.where(a_mask, ts, -1), 1), -1)
        acked_sym = np.where(la >= 0, sent[np.arange(E), np.maximum(la, 0)], -1)
        s_mask = (sent >= 0) & (ts < t)
        ls = np.where(s_mask.any(1), np.argmax(np.where(s_mask, ts, -1), 1), -1)
        last_sym = np.where(ls >= 0, sent[np.arange(E), np.maximum(ls, 0)], -1)
        stale = (ls < 0) | ((t - ls) >= self.timeout)
        need = (g != acked_sym) & ((g != last_sym) | stale)
        return np.where(need, g, SKIP)

class MyopicVoI:
    """Speaker keeps a belief b over the listener's held symbol {nothing,0,1,2} from its own sends and ACKs, assuming
    known fixed delay d_hat, loss p_hat, reverse loss q_hat (= p_hat). Per past send (ascending), the probability m
    that it was delivered (and overwrote the holding): 1 if ACKed; (1-p)q/(p+(1-p)q) if its ack-arrival time passed
    unacked; (1-p) if it has arrived but the ack is not due yet; 0 if still in flight. b <- (1-m) b + m onehot(sym).
    Rule: SEND iff (1 - b[goal]) * (1-p_hat) * min(1, (T-t-1-d_hat)/H0) >= tau, H0 = T/2. The speaker observes
    the goal, so the hazard prior is not needed (it only affects the listener-side belief, not implemented)."""
    def __init__(self, tau=0.3, p_hat=0.0, d_hat=0): self.tau, self.p, self.d = tau, p_hat, d_hat; self.name = f"voi{tau}"
    def belief(self, o):
        sent, ack, t = o["sent"], o["acked"], o["t"]
        E = sent.shape[0]
        b = np.zeros((E, 4)); b[:, 0] = 1.0                      # index 0 = nothing, k+1 = symbol k
        p, q, d = self.p, self.p, self.d
        pnd = (1 - p) * q / max(p + (1 - p) * q, 1e-12)
        for tau in range(t):
            s = sent[:, tau]
            m = np.where(ack[:, tau], 1.0, 0.0)
            if t >= tau + 2 + d: m = np.where(ack[:, tau], 1.0, pnd)
            elif t >= tau + 1 + d: m = np.where(ack[:, tau], 1.0, 1 - p)
            else: m = np.where(ack[:, tau], 1.0, 0.0)
            m = np.where(s >= 0, m, 0.0)
            oh = np.zeros((E, 4)); oh[np.arange(E), np.maximum(s, 0) + 1] = 1.0
            b = (1 - m)[:, None] * b + m[:, None] * oh
        return b
    def __call__(self, o):
        g, t, T = o["goal"], o["t"], o["T"]
        b = self.belief(o)
        score = (1 - b[np.arange(len(g)), g + 1]) * (1 - self.p) * min(1.0, max(0.0, (T - t - 1 - self.d)) / (T / 2))
        return np.where(score >= self.tau, g, SKIP)


# ------------------------------------------------------------------ rollout
def rollout(speaker: Callable, cfg: Cfg, seeds, listener="greedy", ok_override=None):
    seeds = [int(s) for s in seeds]
    E, T = len(seeds), cfg.T
    dr = [_episode_draws(s, T) for s in seeds]
    lm = np.stack([x[0] for x in dr]); p = np.stack([x[1] for x in dr]); v = np.zeros((E, 2))
    goal = np.array([x[2] for x in dr]); redraw = np.stack([x[3] for x in dr]); newg = np.stack([x[4] for x in dr])
    ok_f = np.ones((E, T + TAIL), bool); ok_r = np.ones((E, T + TAIL), bool)
    bad_f = np.zeros((E, T + TAIL), bool)
    if cfg.use_channel:
        reg = cfg.regime()
        for i, s in enumerate(seeds):
            ok, bad = CH.draw_trace(reg, s, T + TAIL, 2)
            ok_f[i], ok_r[i] = ok[:, 0, 1], ok[:, 1, 0]
            bad_f[i] = bad[:, 0, 1]
        if reg.kind == "none":
            ok_f[:] = False; ok_r[:] = False
        if ok_override is not None:
            ok_f, ok_r = ok_override
    if cfg.delay == "u" or isinstance(cfg.delay, tuple):
        dm = cfg.dmax()
        dl = np.stack([np.random.default_rng([s, 4]).integers(0, dm + 1, T) for s in seeds])
    else:
        dl = np.full((E, T), int(cfg.delay))
    INF = 10 ** 6
    sent = np.full((E, T), SKIP, int); arr = np.full((E, T), INF); ack_arr = np.full((E, T), INF)
    budget = np.full(E, cfg.B, float)
    ret = np.zeros(E); rews = np.zeros((E, T)); sends = np.zeros(E, int); acks = np.zeros(E, int)
    spk_actions = np.full((E, T), SKIP); goals = np.zeros((E, T), int)
    ar = np.arange(E)
    prev_held = np.full(E, -1)
    for t in range(T):
        if t > 0 and cfg.h > 0:
            goal = np.where(redraw[:, t] < cfg.h, newg[:, t], goal)
        goals[:, t] = goal
        if cfg.use_channel:
            # listener holding at t depends only on sends at tau < t (arrival >= send + 1), so it can be formed before
            # the speaker acts; it is exposed ONLY to privileged diagnostic speakers (held_true), as is the current
            # forward-link GE state (fbad). lm / p / v: physical world state (declared 'informed speaker' variant,
            # used by the Bayesian and rollout speakers; it never reveals the held symbol or the channel).
            m0 = arr <= t
            k0 = np.where(m0, arr * (T + 1) + np.arange(T)[None, :], -1)
            held0 = np.where(m0.any(1), sent[ar, np.argmax(k0, 1)], -1)
            o = dict(t=t, T=T, goal=goal.copy(), sent=sent.copy(), acked=ack_arr <= t, budget=budget.copy(), cfg=cfg,
                     held_true=held0, fbad=bad_f[:, t].copy(), lm=lm, p=p.copy(), v=v.copy(), dl=dl,
                     seed_base=seeds[0])
            a = np.asarray(speaker(o)).astype(int)
            a = np.where(budget > 0, a, SKIP)
            snd = a >= 0
            sent[:, t] = np.where(snd, a, SKIP); spk_actions[:, t] = sent[:, t]
            budget = budget - snd
            sends += snd
            deliv = snd & ok_f[:, t]
            arr[:, t] = np.where(deliv, t + 1 + dl[:, t], INF)
        # listener view at step t: packets with arrival <= t (sent at tau < t); ties -> later send wins
        if cfg.use_channel:
            mask = arr <= t
            key = np.where(mask, arr * (T + 1) + np.arange(T)[None, :], -1)
            j = np.argmax(key, 1)
            held = np.where(mask.any(1), sent[ar, j], -1)
        else:
            held = prev_held
        # acks: listener acks each packet arriving exactly at step t
        if cfg.use_channel:
            new = arr == t
            acks += new.sum(1)
            ack_arr = np.where(new & ok_r[:, [t]], t + 1, ack_arr)
        if listener == "oracle":
            held = goal.copy()
        mv = listener_greedy(held, lm, p, v)
        p, v = physics(p, v, mv)
        r = -np.sum((p - lm[ar, goal]) ** 2, 1)
        rews[:, t] = r; ret += r
        if not cfg.use_channel:
            prev_held = goal.copy()   # always-send, no loss: symbol sent at t visible at t+1
    bits = sends * (BITS_PAYLOAD + HEADER_BITS)
    return dict(ret=ret, rews=rews, sends=sends, acks=acks, payload_bits=sends * BITS_PAYLOAD,
                header_bits=sends * HEADER_BITS, ack_bits=acks * ACK_BITS, bits=bits,
                spk_actions=spk_actions, goals=goals, arr=arr, ack_arr=ack_arr, ok_f=ok_f, ok_r=ok_r, bad_f=bad_f)


def evaluate(policy, cfg: Cfg, seeds, listener="greedy"):
    r = rollout(policy, cfg, seeds, listener)
    return dict(mean_return=float(r["ret"].mean()), sends=float(r["sends"].mean()), bits=float(r["bits"].mean()),
                returns=r["ret"], raw=r)


def make_policy(name, cfg: Cfg):
    p, d = cfg.loss_p(), cfg.dmax()
    return {"always": Always(), "never": Never(), "periodic5": Periodic(5), "onchange": SendOnChange(3),
            "voi": MyopicVoI(0.3, p_hat=min(p, 0.9), d_hat=d)}[name]


def main():
    seeds = np.arange(23_000_000, 23_000_000 + 200)
    print(f"{'B':>4} {'h':>5} {'loss':>5} {'d':>3} {'policy':>9} {'return':>8} {'sends':>6} {'bits':>6}")
    base = evaluate(Never(), Cfg(), seeds)["mean_return"]
    orc = evaluate(Never(), Cfg(), seeds, listener="oracle")["mean_return"]
    print(f"no-comm return {base:.2f}   oracle-listener (privileged) {orc:.2f}")
    for h in (0.0, 0.1):
        for B in (2, np.inf):
            for loss in ("R1", "R3", "R5b4"):
                for d in (0, 2):
                    cfg = Cfg(B=B, h=h, loss=loss, delay=d)
                    for pn in ("always", "periodic5", "onchange", "voi"):
                        e = evaluate(make_policy(pn, cfg), cfg, seeds)
                        print(f"{B:>4} {h:>5} {loss:>5} {d:>3} {pn:>9} {e['mean_return']:8.2f} {e['sends']:6.1f} {e['bits']:6.0f}")


if __name__ == "__main__":
    main()
