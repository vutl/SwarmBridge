"""Non-learned communication policies for the external speaker-listener benchmark (external-benchmark.md s5, s8).

All speakers see what the adapter v0 speaker sees (goal, t, own sends, causal ACKs, budget) plus the physical world
state (landmarks, listener position and velocity; declared 'informed speaker' variant, s8a). They never see the
listener's held symbol or the channel state, except the privileged diagnostics (priv_held: the listener's current
held symbol; priv_chan: the current forward-link GE state), which mirror the PRef decomposition (v/w vs F).

  NeverAfterFirst        send the goal at t = 0 only
  Periodic(P)            (speaker_listener.Periodic) send every P steps
  SendOnChange(timeout)  (speaker_listener.SendOnChange) event-triggered with ACK-based retransmission
  MyopicVoI(tau)         (speaker_listener.MyopicVoI) adapter v0 heuristic score
  Bayes(lam)             belief over the held symbol (own sends + ACKs, delivery probabilities from the channel
                         model; GE: forward-state HMM filter on ACK outcomes), one-step value of SEND by
                         deterministic listener simulation; SEND iff expected gain > lam
  Rollout(lam)           observation-aware Monte-Carlo rollout (PRef C0c analogue): hidden state (held symbol,
                         in-flight deliveries, forward GE state) sampled from the speaker's belief, future channel /
                         ACKs / goal hazard sampled, continuation = SendOnChange reacting to the simulated ACKs;
                         SEND iff Q(SEND) - Q(SKIP) > 0 with Q = return - lam * sends (common random numbers)
"""
from __future__ import annotations

import numpy as np

import speaker_listener as S

SKIP = S.SKIP


def _dhat(cfg):
    return cfg.dmax()


def _chan(cfg):
    """(kind, p_fwd_mean, q_rev_mean, e_good, e_bad, pi_b, p_gb, p_bg) of the speaker's channel model."""
    r = cfg.regime()
    if r.kind == "ge":
        pi_b, p_gb, p_bg = r.ge_params()
        return "ge", r.mean_loss, r.mean_loss, r.e_good, r.e_bad, pi_b, p_gb, p_bg
    p = cfg.loss_p()
    return r.kind, p, p, p, p, 0.0, 0.0, 1.0


class NeverAfterFirst:
    name = "first"

    def __call__(self, o):
        return o["goal"].copy() if o["t"] == 0 else np.full(len(o["goal"]), SKIP)


# ------------------------------------------------------------------ speaker-side inference
def forward_state_filter(o, cfg):
    """P(forward link Bad at t) given own sends and ACK outcomes (GE HMM; zeros for non-GE). An ACK for a send at tau
    is due at tau + 2 + d (fixed d; dmax for uniform delay); outcome likelihoods (1-e_s)(1-q) / 1-(1-e_s)(1-q)."""
    kind, _, q, eg, eb, pi_b, p_gb, p_bg = _chan(cfg)
    sent, ack, t = o["sent"], o["acked"], o["t"]
    E = sent.shape[0]
    if kind != "ge":
        return np.zeros(E)
    d = _dhat(cfg)
    a = np.full(E, pi_b)                                  # P(Bad) at step 0
    for tau in range(t):
        snd = sent[:, tau] >= 0
        due = t >= tau + 2 + d
        okb, okg = (1 - eb) * (1 - q), (1 - eg) * (1 - q)
        lb = np.where(ack[:, tau], okb, 1 - okb)
        lg = np.where(ack[:, tau], okg, 1 - okg)
        use = snd & (due | ack[:, tau])
        lb = np.where(use, lb, 1.0); lg = np.where(use, lg, 1.0)
        num = a * lb
        a = num / np.maximum(num + (1 - a) * lg, 1e-300)
        a = a * (1 - p_bg) + (1 - a) * p_gb                 # propagate to tau + 1
    return a


def delivery_probs(o, cfg, priv_chan=False):
    """per past send tau: P(delivered); and P(a send now is delivered)."""
    kind, p, q, eg, eb, *_ = _chan(cfg)
    sent, ack, t = o["sent"], o["acked"], o["t"]
    E = sent.shape[0]
    if kind == "ge":
        pb = o["fbad"].astype(float) if priv_chan else forward_state_filter(o, cfg)
        p_now = 1 - (pb * eb + (1 - pb) * eg)
    else:
        p_now = np.full(E, 1 - p)
    return p_now, p, q


def held_belief(o, cfg, eventual=False):
    """b over {nothing, 0, 1, 2} (index 0 = nothing). Per past send in send order: m = 1 if ACKed; else (1-p)q /
    (p + (1-p)q) once its ACK is overdue; (1-p) if it arrived but the ACK is not due; in flight: 0 (current belief)
    or (1-p) (eventual belief, used for decisions so that in-flight packets are not duplicated)."""
    _, p, q, *_ = _chan(cfg)
    sent, ack, t = o["sent"], o["acked"], o["t"]
    E = sent.shape[0]
    d = _dhat(cfg)
    b = np.zeros((E, 4)); b[:, 0] = 1.0
    pnd = (1 - p) * q / max(p + (1 - p) * q, 1e-12)
    for tau in range(t):
        s = sent[:, tau]
        if t >= tau + 2 + d:
            m = np.where(ack[:, tau], 1.0, pnd)
        elif t >= tau + 1 + d:
            m = np.where(ack[:, tau], 1.0, 1 - p)
        else:
            m = np.where(ack[:, tau], 1.0, (1 - p) if eventual else 0.0)
        m = np.where(s >= 0, m, 0.0)
        oh = np.zeros((E, 4)); oh[np.arange(E), np.maximum(s, 0) + 1] = 1.0
        b = (1 - m)[:, None] * b + m[:, None] * oh
    return b


def sim_listener(lm, goal, p, v, t, T, k1, k2, sw):
    """deterministic scripted listener from step t: held k1 for steps < sw, k2 from sw; return of steps t..T-1."""
    E = len(goal)
    ar = np.arange(E)
    tot = np.zeros(E)
    for s in range(t, T):
        held = np.where(s < sw, k1, k2)
        mv = S.listener_greedy(held, lm, p, v)
        p, v = S.physics(p, v, mv)
        tot += -np.sum((p - lm[ar, goal]) ** 2, 1)
    return tot


class Bayes:
    """one-step value of information: gain = P(deliver now) * sum_k b_k [R(k -> goal at t+1+d) - R(k throughout)],
    b = eventual belief over the held symbol; SEND iff gain > lam."""

    def __init__(self, lam, priv_held=False, priv_chan=False, inflight=False):
        # inflight (added 16/12 after the s8 run started; default keeps the s8 behaviour): with priv_held, still apply
        # the speaker's own possibly-in-flight sends (tau + 1 + d_hat > t) with weight (1-p) on top of the true
        # holding, as the non-privileged eventual belief does. Without it, _H duplicates in-flight packets when d > 0.
        self.lam, self.ph, self.pc, self.inflight = lam, priv_held, priv_chan, inflight
        self.name = f"bayes{lam}" + ("_H" if priv_held else "") + ("_C" if priv_chan else "") + ("e" if inflight else "")

    def __call__(self, o):
        cfg, t, T, g = o["cfg"], o["t"], o["T"], o["goal"]
        E = len(g)
        if self.ph:
            b = np.zeros((E, 4)); b[np.arange(E), o["held_true"] + 1] = 1.0
            if self.inflight:
                _, p_, *_ = _chan(cfg)
                d_ = _dhat(cfg)
                for tau in range(max(0, t - d_), t):
                    s_ = o["sent"][:, tau]
                    m_ = np.where(s_ >= 0, np.where(o["acked"][:, tau], 1.0, 1 - p_), 0.0)
                    oh = np.zeros((E, 4)); oh[np.arange(E), np.maximum(s_, 0) + 1] = 1.0
                    b = (1 - m_)[:, None] * b + m_[:, None] * oh
        else:
            b = held_belief(o, cfg, eventual=True)
        p_now, _, _ = delivery_probs(o, cfg, self.pc)
        d = _dhat(cfg)
        sw = t + 1 + d
        gain = np.zeros(E)
        for k in range(4):
            if not (b[:, k] > 0).any():
                continue
            kk = np.full(E, k - 1)
            r_send = sim_listener(o["lm"], g, o["p"], o["v"], t, T, kk, g, sw)
            r_skip = sim_listener(o["lm"], g, o["p"], o["v"], t, T, kk, kk, sw)
            gain += b[:, k] * (r_send - r_skip)
        gain *= p_now
        return np.where(gain > self.lam, g, SKIP)


class Rollout:
    """observation-aware MC rollout, continuation SendOnChange(timeout) on simulated ACKs; Q = return - lam * sends."""

    def __init__(self, lam, timeout=3, M=32, priv_held=False, priv_chan=False, stream=97):
        self.lam, self.to, self.M, self.ph, self.pc, self.stream = lam, timeout, M, priv_held, priv_chan, stream
        self.name = f"roll{lam}" + ("_H" if priv_held else "") + ("_C" if priv_chan else "")
        self.ep_seed = None

    def __call__(self, o):
        cfg, t, T, g0 = o["cfg"], o["t"], o["T"], o["goal"]
        E, M = len(g0), self.M
        kind, p, q, eg, eb, pi_b, p_gb, p_bg = _chan(cfg)
        d = _dhat(cfg)
        sent0, ack0, budget0 = o["sent"], o["acked"], o["budget"]
        rng = np.random.default_rng([self.stream, int(o.get("seed_base", 0)), t])
        R = E * M
        rep = lambda x: np.repeat(x, M, axis=0)
        sent = rep(sent0[:, :t]); acked_known = rep(ack0[:, :t])
        INF = 10 ** 6
        # ---- sample hidden past: delivery of every past send consistent with the speaker's information
        arr = np.full((R, T + 3 + d), INF); ackt = np.full((R, T + 3 + d), INF)
        for tau in range(t):
            snd = sent[:, tau] >= 0
            a_t = tau + 1 + d
            known = acked_known[:, tau]
            if t >= tau + 2 + d:
                m = (1 - p) * q / max(p + (1 - p) * q, 1e-12)
            elif t >= a_t:
                m = 1 - p
            else:
                m = 1 - p
            dlv = snd & (known | (rng.random(R) < m))
            arr[:, tau] = np.where(dlv, a_t, INF)
            # ack: known ones already arrived (time irrelevant, <= t); a delivered packet whose ack is not yet due
            # gets a sampled reverse draw; an overdue unacked delivered packet lost its ack.
            fut = dlv & ~known & (a_t + 1 > t)
            ackt[:, tau] = np.where(known, 0, np.where(fut & (rng.random(R) >= q), a_t + 1, INF))
        if self.ph:                                          # privileged: force the current holding to the truth
            ht = rep(o["held_true"])
        # forward state at t
        if kind == "ge":
            pb = rep(o["fbad"].astype(float) if self.pc else forward_state_filter(o, cfg))
            st = rng.random(R) < pb
        else:
            st = np.zeros(R, bool)
        lm, P0, V0 = rep(o["lm"]), rep(o["p"]), rep(o["v"])
        h = cfg.h
        U_ch = rng.random((T + 1, R)); U_tr = rng.random((T + 1, R)); U_rv = rng.random((T + 1, R))
        U_hz = rng.random((T + 1, R)); G_hz = rng.integers(0, 3, (T + 1, R))
        res = []
        for first in (True, False):
            snt = np.full((R, T), SKIP); snt[:, :t] = sent
            ar_ = arr.copy(); ak = ackt.copy()
            bud = rep(budget0).astype(float)
            g = rep(g0).copy(); pp, vv = P0.copy(), V0.copy(); s_ = st.copy()
            tot = np.zeros(R); nsend = np.zeros(R)
            rows = np.arange(R)
            for s in range(t, T):
                if s > t and h > 0:
                    g = np.where(U_hz[s] < h, G_hz[s], g)
                if s > t:
                    s_ = np.where(s_, U_tr[s] >= p_bg, U_tr[s] < p_gb) if kind == "ge" else s_
                # action
                if s == t:
                    a = np.where(first, g, SKIP) if first else np.full(R, SKIP)
                else:
                    acked = ak[:, :T] <= s
                    oo = dict(t=s, goal=g, sent=snt, acked=acked)
                    a = S.SendOnChange(self.to)(oo)
                a = np.where(bud > 0, a, SKIP)
                snd = a >= 0
                snt[:, s] = np.where(snd, a, SKIP)
                bud -= snd; nsend += snd
                e = np.where(s_, eb, eg) if kind == "ge" else np.full(R, p)
                okf = U_ch[s] >= e
                dl = snd & okf
                ar_[:, s] = np.where(dl, s + 1 + d, INF)
                ak[:, s] = np.where(dl & (U_rv[s] >= q), s + 2 + d, INF)
                # holding at s
                mask = ar_[:, :T] <= s
                if self.ph:
                    # privileged: the holding at t is the true one; only packets arriving after t can overwrite it
                    mask = mask & (ar_[:, :T] > t)
                key = np.where(mask, ar_[:, :T] * (T + 1) + np.arange(T)[None, :], -1)
                held = np.where(mask.any(1), snt[rows, np.argmax(key, 1)], ht if self.ph else -1)
                mv = S.listener_greedy(held, lm, pp, vv)
                pp, vv = S.physics(pp, vv, mv)
                tot += -np.sum((pp - lm[rows, g]) ** 2, 1)
            res.append((tot - self.lam * nsend).reshape(E, M).mean(1))
        send = (res[0] > res[1]) & (budget0 > 0)
        return np.where(send, g0, SKIP)
