"""Stochastic agent-to-agent link for the A1-0 screen (protocol a1-benchmark-protocol.md, Revision 1).

Topology T2: every agent broadcasts one packet per step; each ordered pair (sender j -> receiver i) has its own
loss process. Packets created at step s arrive at s + lag (lag >= 1; all screen regimes use lag 1).

Delivery is action-independent here, so the whole link history of an episode is a pre-drawn trace
ok[s, j, i] (packet of j created at s reaches i). Traces are drawn from the episode seed only (common random
numbers): the same seed gives the same trace for every method, and the loss uniforms are shared across regimes.

Receiver state (all derived causally from the trace, see `schedule` and the event-driven reference
`reference_events`, which the tests compare):
- held_s[t, i, j]: creation step of the newest packet from j that i has received by decision step t (-1: none).
  "Hold" rule: the receiver keeps the newest-created delivered packet; age at use = t - held_s.
- conf_s[t, i, j]: newest creation step of i's own packets that i KNOWS j received, learned only from the
  receipt field of packets from j that reached i by t (no free ACK channel).

Receipt encoding (Revision 1, cheap): packet (j, s) carries, for every teammate k != j, a W-bit bitmap:
bit w (w = 1..W) = "j had received k's packet created at s - w by step s". Header per packet =
creation step mod 16 (4 bits; decoded at arrival, where the in-flight age is < A_max = 8 < 16; the receiver
keeps the arrival-time decode, so a held packet may be older than 16 steps at use)
+ sender ID ceil(log2 N) bits + W (N - 1) receipt bits. N = 3, W = 1: 4 + 2 + 2 = 8 bits.
(N = 5, W = 1: 4 + 3 + 4 = 11 bits, vs 8 + 3 + 40 = 51 bits for the original 8-bit-per-teammate vector.)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SEQ_BITS = 4


@dataclass(frozen=True)
class Regime:
    name: str
    kind: str            # none | ideal | iid | ge
    lag: int = 1
    p: float = 0.0       # iid loss probability
    burst: float = 1.0   # GE mean Bad duration (steps) = 1 / p_BG
    mean_loss: float = 0.3
    e_good: float = 0.01
    e_bad: float = 1.0

    def ge_params(self):
        pi_b = (self.mean_loss - self.e_good) / (self.e_bad - self.e_good)
        p_bg = 1.0 / self.burst
        p_gb = pi_b * p_bg / (1.0 - pi_b)
        return pi_b, p_gb, p_bg


REGIMES = {
    "R0": Regime("R0", "none"),
    "R1": Regime("R1", "ideal"),
    "R3": Regime("R3", "iid", p=0.3),
    "R5b4": Regime("R5b4", "ge", burst=4.0),
    "R5b1": Regime("R5b1", "ge", burst=1.0),
    "R5b16": Regime("R5b16", "ge", burst=16.0),
}


def header_bits(n_agents: int, W: int = 1) -> int:
    return SEQ_BITS + int(math.ceil(math.log2(n_agents))) + W * (n_agents - 1)


def draw_trace(regime: Regime, seed: int, T: int, N: int):
    """Returns ok (T, N, N) bool [s, sender, receiver] and the hidden link state bad (T, N, N) bool (GE only;
    zeros otherwise). Diagonal is True (own packet). Uniform streams are shared across regimes (CRN)."""
    u_loss = np.random.default_rng([int(seed), 2]).random((T, N, N))
    bad = np.zeros((T, N, N), bool)
    if regime.kind == "none":
        ok = np.zeros((T, N, N), bool)
    elif regime.kind == "ideal":
        ok = np.ones((T, N, N), bool)
    elif regime.kind == "iid":
        ok = u_loss >= regime.p
    elif regime.kind == "ge":
        pi_b, p_gb, p_bg = regime.ge_params()
        g = np.random.default_rng([int(seed), 3])
        u0 = g.random((N, N))
        u_tr = g.random((T, N, N))
        st = u0 < pi_b
        for s in range(T):
            if s > 0:
                st = np.where(st, u_tr[s] >= p_bg, u_tr[s] < p_gb)
            bad[s] = st
        e = np.where(bad, regime.e_bad, regime.e_good)
        ok = u_loss >= e
    else:
        raise ValueError(regime.kind)
    idx = np.arange(N)
    ok[:, idx, idx] = True
    return ok, bad


def draw_traces(regime: Regime, seeds, T: int, N: int):
    oks, bads = zip(*(draw_trace(regime, int(s), T, N) for s in seeds))
    return np.stack(oks), np.stack(bads)


def schedule(ok: np.ndarray, lag: int = 1, W: int = 1, a_max: int = 8):
    """Vectorised receiver state from traces ok (E, T, N, N). Returns held_s, conf_s (E, T, N, N) int64,
    indexed [e, t, receiver i, sender j]. Uses only packets with arrival step <= t (causal)."""
    E, T, N, _ = ok.shape
    assert lag >= 1
    okr = np.swapaxes(ok, 2, 3)  # [e, s, i(recv), j(send)]
    held = np.full((E, T, N, N), -1, np.int64)
    conf = np.full((E, T, N, N), -1, np.int64)
    cur_h = np.full((E, N, N), -1, np.int64)
    cur_c = np.full((E, N, N), -1, np.int64)
    for t in range(T):
        s = t - lag
        if s >= 0:
            arr = okr[:, s]                                  # packets created at s arriving now
            cur_h = np.where(arr, s, cur_h)                  # newest-created (lag fixed -> in order)
            # receipt bits carried by packet (j, s) about receiver i's packets created at s - w
            for w in range(1, W + 1):
                q = s - w
                if q < 0:
                    continue
                # j had received i's packet q by step s  <=>  ok[q, i, j] and q + lag <= s
                if q + lag <= s:
                    bit = ok[:, q]                           # [e, i(send of q), j(recv of q)] -> bit for (i, j)
                    cur_c = np.where(arr & bit & (cur_c < q), q, cur_c)
        held[:, t] = cur_h
        conf[:, t] = cur_c
    eye = np.eye(N, dtype=bool)
    held[:, :, eye] = -1
    conf[:, :, eye] = -1
    return held, conf


def reference_events(ok1: np.ndarray, lag: int = 1, W: int = 1, a_max: int = 8):
    """Event-driven reference for ONE episode (ok1: (T, N, N)): explicit packets with headers and receipt
    bitmaps travel through queues. Used by the tests to check `schedule`."""
    T, N, _ = ok1.shape
    recv_log = np.zeros((N, N, T), bool)       # recv_log[j, k, q]: j has received k's packet q
    held = np.full((T, N, N), -1, np.int64)
    conf = np.full((T, N, N), -1, np.int64)
    cur_h = np.full((N, N), -1, np.int64)
    cur_c = np.full((N, N), -1, np.int64)
    inflight = []                              # (arrival, sender, s, receipt bitmap {k: [bits]})
    for t in range(T):
        # 1. deliveries arriving at t
        for (arr_t, j, s, rec) in [p for p in inflight if p[0] == t]:
            for i in range(N):
                if i == j or not ok1[s, j, i]:
                    continue
                recv_log[i, j, s] = True
                if s > cur_h[i, j]:
                    cur_h[i, j] = s
                for w, b in enumerate(rec[i], start=1):
                    if b and s - w > cur_c[i, j]:
                        cur_c[i, j] = s - w
        inflight = [p for p in inflight if p[0] != t]
        held[t], conf[t] = cur_h, cur_c
        # 2. every agent sends a packet created at t with receipts of what it has by t
        for j in range(N):
            rec = {k: [bool(recv_log[j, k, t - w]) if t - w >= 0 else False for w in range(1, W + 1)]
                   for k in range(N) if k != j}
            inflight.append((t + lag, j, t, rec))
    return held, conf


@dataclass
class Ledger:
    packets_sent: int = 0
    payload_bits: int = 0
    header_bits: int = 0
    total_bits: int = 0
    pairs_delivered: int = 0
    bits_delivered: int = 0
    agent_steps: int = 0


def ledger(ok: np.ndarray, ep_len: np.ndarray, payload_bits: int, W: int = 1, lag: int = 1,
           comm: bool = True) -> Ledger:
    """Bit ledger for a batch of episodes. Every agent sends one packet per step while its episode runs.
    A pair delivery counts if the packet arrives before the episode ends (arrival < ep_len)."""
    E, T, N, _ = ok.shape
    L = Ledger()
    L.agent_steps = int(ep_len.sum()) * N
    if not comm:
        return L
    hb = header_bits(N, W)
    n_pk = int(ep_len.sum()) * N
    L.packets_sent = n_pk
    L.payload_bits = n_pk * payload_bits
    L.header_bits = n_pk * hb
    L.total_bits = L.payload_bits + L.header_bits
    s_idx = np.arange(T)[None, :]
    used = (s_idx + lag) < ep_len[:, None]                       # (E, T)
    off = ~np.eye(N, dtype=bool)
    L.pairs_delivered = int((ok & used[:, :, None, None] & off).sum())
    L.bits_delivered = L.pairs_delivered * (payload_bits + hb)
    return L
