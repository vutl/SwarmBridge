"""Channel regimes for the UAV3D harness (reports/phases/2026-12-15_cisdm/channel-regimes-design.md).

Data link fleet sender s -> receiver r and ACK link r -> s. All realisations are common random numbers keyed by
(seed, frame, sender, receiver), independent of the actions, so every method in a regime faces the same channel:
  data delay  U{0..dmax}: rng((seed, f, s, r, 913)).integers(0, dmax + 1)  (dmax = 2 -> planning2.delay_actual exactly)
  data loss   i.i.d.: rng((seed, f, s, r, 914)).random() < loss
              Gilbert-Elliott: one chain per (seed, s, r) over frames (rng((seed, s, r, 915))), started from the
              stationary distribution; loss 1 in Bad, 0 in Good; P(B -> G) = 1 / burst, P(G -> B) = pi / (1 - pi) / burst
  ACK         sent at arrival, received one frame later plus extra U{0..ack_extra} (rng((seed, f, s, r, 916))), lost
              w.p. ack_loss (rng((seed, f, s, r, 917))).
A packet sent at f: lost -> never arrives, no ACK; otherwise arrives at due = f + d and its ACK reaches the sender at
due + 1 + e unless the ACK is lost. Timeout (the latest possible ACK) = dmax + 1 + ack_extra frames after sending.

Also the regime-aware sender-side P(arrived) used by the analytical belief (known_packets, same row format as
rxbelief.known_packets): mode 'true' knows the regime parameters (SAB-p; Gilbert-Elliott: conditioned on the nearest
resolved own packet of the same link); mode 'online' knows the delay bounds only and estimates the no-ACK probability of
its link from its own resolved packets (Beta(1, 9) prior), attributing it entirely to data loss (no ACK-loss model).
"""
import functools
from dataclasses import dataclass

import numpy as np

BIG = 10 ** 6          # view due of a packet whose ACK has not arrived (due + 1 <= f never holds)
ACK_BITS = 16
BETA_PRIOR = (1.0, 9.0)


@dataclass(frozen=True)
class Regime:
    name: str
    dmax: int = 2
    loss: float = 0.0
    burst: float = 0.0          # mean Bad-burst length in frames (0 = i.i.d. loss)
    ack_extra: int = 0
    ack_loss: float = 0.0

    @property
    def timeout(self):
        return self.dmax + 1 + self.ack_extra

    @property
    def legacy(self):
        """identical to the reliable harness (planning2.delay_actual, no loss, ACK at arrival + 1)."""
        return self.dmax == 2 and self.loss == 0.0 and self.ack_extra == 0 and self.ack_loss == 0.0

    @property
    def ge(self):
        return self.burst > 0 and self.loss > 0

    def ge_rates(self):
        p_bg = 1.0 / self.burst
        p_gb = self.loss / (1.0 - self.loss) * p_bg
        return p_gb, p_bg


REGIMES = {
    "R0": Regime("R0"),
    "D4": Regime("D4", dmax=4),
    "Li10": Regime("Li10", loss=0.1),
    "Li30": Regime("Li30", loss=0.3),
    "Lb10": Regime("Lb10", loss=0.1, burst=4.0),
    "Lb30": Regime("Lb30", loss=0.3, burst=4.0),
    "Li30A": Regime("Li30A", loss=0.3, ack_extra=2, ack_loss=0.3),
    "Lb30A": Regime("Lb30A", loss=0.3, burst=4.0, ack_extra=2, ack_loss=0.3),
}
ORDER = ["R0", "Li30", "Lb30", "Li30A", "Lb30A", "Li10", "Lb10", "D4"]


def regime(name):
    return REGIMES[name]


# ----------------------------------------------------------------------------- realisations
def delay(reg, seed, f, s, r):
    return int(np.random.default_rng((int(seed), int(f), int(s), int(r), 913)).integers(0, reg.dmax + 1))


@functools.lru_cache(maxsize=4096)
def ge_chain(seed, s, r, loss, burst, n=512):
    """Bad-state indicator per frame (0..n-1) of the link s -> r."""
    reg = Regime("_", loss=loss, burst=burst)
    p_gb, p_bg = reg.ge_rates()
    u = np.random.default_rng((int(seed), int(s), int(r), 915)).random(n + 1)
    st = np.zeros(n, bool)
    b = u[0] < loss
    for k in range(n):
        st[k] = b
        b = (u[k + 1] >= p_bg) if b else (u[k + 1] < p_gb)
    return st


def lost(reg, seed, f, s, r):
    if reg.loss <= 0:
        return False
    if reg.ge:
        return bool(ge_chain(int(seed), int(s), int(r), reg.loss, reg.burst)[int(f)])
    return bool(np.random.default_rng((int(seed), int(f), int(s), int(r), 914)).random() < reg.loss)


def packet(reg, seed, f, s, r):
    """(lost, due or None, ack frame or None) of a packet sent at f on s -> r."""
    if lost(reg, seed, f, s, r):
        return True, None, None
    due = f + delay(reg, seed, f, s, r)
    e = int(np.random.default_rng((int(seed), int(f), int(s), int(r), 916)).integers(0, reg.ack_extra + 1)) \
        if reg.ack_extra else 0
    al = reg.ack_loss > 0 and bool(np.random.default_rng((int(seed), int(f), int(s), int(r), 917)).random() < reg.ack_loss)
    return False, due, (None if al else due + 1 + e)


# ----------------------------------------------------------------------------- sender view
def sender_view(sent, f, reg, view):
    """sent: [(sent_f, sender, tid, due|None, ack|None, pkt)] in send order, all sent before f.
    Returns (sent_log view [(sent_f, sender, tid, view_due, ts)], in-flight view [(sent_f, pkt)], table view).
    view 'ack': table = ACKed packets (inserted in ACK order, then send order, as planning3 inserts arrivals);
    view 'opt': additionally every timed-out unACKed packet, assumed delivered (inserted at its timeout).
    With a legacy regime both views equal the true (sent_log, in-flight, table) of the reliable harness."""
    import planning3 as P3
    T_o = reg.timeout
    vlog, infl, ev = [], [], []
    for n, (sf, snd, tid, due, ack, pkt) in enumerate(sent):
        if ack is not None and ack <= f:
            vlog.append((sf, snd, tid, ack - 1, pkt[5]))
            ev.append((ack, n, pkt))
        elif f - sf < T_o:
            vlog.append((sf, snd, tid, BIG, pkt[5]))
            infl.append((sf, pkt))
        elif view == "opt":
            vlog.append((sf, snd, tid, sf + T_o - 1, pkt[5]))
            ev.append((sf + T_o, n, pkt))
        else:
            vlog.append((sf, snd, tid, BIG, pkt[5]))
    ev.sort(key=lambda x: (x[0], x[1]))
    tab = {}
    for _, _, pkt in ev:
        tab, _ = P3.arrive(tab, [(0, pkt)], 0)
    return vlog, infl, tab


# ----------------------------------------------------------------------------- regime-aware belief
def p_d_le(k, dmax):
    if k < 0:
        return 0.0
    return min(1.0, (k + 1) / (dmax + 1.0))


def p_ack_by(dm, reg):
    """P(d + 1 + e <= dm) for a delivered packet."""
    E = reg.ack_extra
    return sum(p_d_le(dm - 1 - e, reg.dmax) for e in range(E + 1)) / (E + 1.0)


def p_held_noack(dm, loss, reg, ack_loss=None):
    """P(arrived by f | not ACKed by f), packet sent dm frames before f."""
    a = reg.ack_loss if ack_loss is None else ack_loss
    pa = p_ack_by(dm, reg)
    num = (1.0 - loss) * (p_d_le(dm, reg.dmax) - (1.0 - a) * pa)
    den = 1.0 - (1.0 - loss) * (1.0 - a) * pa
    return float(num / den) if den > 1e-12 else 0.0


def _ge_cond(reg, sf, ref):
    """P(Bad at sf | nearest resolved own packet of the link: (sf', P(Bad at sf')))."""
    if ref is None:
        return reg.loss
    p_gb, p_bg = reg.ge_rates()
    lam = 1.0 - p_gb - p_bg
    sf2, b0 = ref
    return float(reg.loss + (b0 - reg.loss) * lam ** abs(sf - sf2))


def known_packets(sent_log, s, f, seed, reg, mode):
    """regime-aware rxbelief.known_packets (same rows: sent_f, sender, tid, ts, own, p_arr, d_min, revealed_delay).
    sent_log is the sender view (view_due = ACK frame - 1, BIG if no ACK yet / never)."""
    T_o = reg.timeout
    own_res = []                                  # resolved own packets of the link s -> r: (sf, acked)
    for x in sent_log:
        sf, snd = int(x[0]), int(x[1])
        if snd != s or sf >= f:
            continue
        acked = x[3] + 1 <= f
        if acked or f - sf >= T_o:
            own_res.append((sf, acked))
    if mode == "online":
        n_no = sum(1 for _, a in own_res if not a)
        loss_hat = (n_no + BETA_PRIOR[0]) / (len(own_res) + BETA_PRIOR[0] + BETA_PRIOR[1])
        ack_loss = 0.0
    else:
        loss_hat, ack_loss = reg.loss, reg.ack_loss
        # P(Bad) of a resolved packet: ACKed -> Good; timed out unACKed -> lost, or delivered with its ACK lost
        q_lost = reg.loss / max(reg.loss + (1 - reg.loss) * ack_loss, 1e-12) if reg.loss > 0 else 0.0
        refs = [(sf2, 0.0 if a else q_lost) for sf2, a in own_res]
    out = []
    for x in sent_log:
        sf, snd, tid, due, ts = int(x[0]), int(x[1]), int(x[2]), x[3], x[4]
        if sf >= f:
            continue
        dm = f - sf
        if snd == s:
            if due + 1 <= f:
                out.append((sf, snd, tid, ts, True, 1.0, dm, float(due - sf)))
            else:
                if mode == "online" or not reg.ge:
                    ell = loss_hat
                else:
                    others = [rr for rr in refs if rr[0] != sf]
                    ref = min(others, key=lambda rr: abs(rr[0] - sf)) if others else None
                    ell = _ge_cond(reg, sf, ref)
                out.append((sf, snd, tid, ts, True, p_held_noack(dm, ell, reg, ack_loss), dm, np.nan))
        else:
            lo, due_o, _ = packet(reg, seed, sf, snd, s)          # overheard on the snd -> s link
            if not lo and due_o <= f:
                out.append((sf, snd, tid, ts, False, (1.0 - loss_hat) * p_d_le(dm, reg.dmax), dm, np.nan))
    return out
