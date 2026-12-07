"""SwarmWM uplink simulator (review R7): block-level link adaptation for object-level messages from K UAVs to a ground
base station (BS) over M channels, at 10 ms blocks inside perception frames.

Frames: UAV3D frame steps are irregular (0.1-1.55 s, median ~0.5 s; s0-revision-r1.md R6), so the frame grid is
given as absolute frame times (frame_times); frame_s is only the default uniform step.

Re-uses Paper A's PHY abstraction (env_la: logistic BLER waterfall around the LTE CQI thresholds, delayed CQI, OLLA,
ARQ without soft combining, atomic codewords) and Paper A's air-to-ground channel (env: elevation-dependent LoS
probability, FSPL + excess loss, Rician K in LoS, Rayleigh in NLoS). The formulas are re-implemented here without the
gym dependencies; test_uplink.py checks that bler / cqi_for equal env_la's.

Timing, re-derived in physical units for 10 ms blocks (R7; see reports/phases/2026-12-07_swarmwm/s0-revision-r1.md):
  * small-scale fading: UAV speed 5-15 m/s at 2.4 GHz -> Doppler 40-120 Hz -> coherence time ~3.5-10 ms, i.e. about
    one block: fading is redrawn every block (env_la la_fade="block"). A CQI report therefore tracks only the
    large-scale state; OLLA absorbs the fast-fading margin.
  * LoS / NLoS state: spatially consistent AR(1) in travelled distance (Gudmundson, decorrelation distance
    los_corr_m, default 30 m), updated per frame; i.i.d. per frame would flip LoS every frame step (unphysical).
  * CQI feedback delay: fb_delay_blocks (default 1 block = 10 ms; NR CSI reporting is a few ms, so this is
    conservative); report error cqi_sigma dB.
  * ARQ: a NACKed codeword is retransmitted from the next block (NR HARQ RTT is a few ms < 1 block); no combining.
  * OLLA: updated on every ACK / NACK (per block), step 0.5 dB, BLER target 10 %.
  * deadline: every message has an absolute expiry time; it is dropped at the first block start after it expires
    (bits already sent are wasted, airtime charged).
  * controller latency: a decision taken for frame f at time t_f becomes active at the first block boundary
    >= t_f + latency; transmissions before that use the previous queue (R7: latency enters the timeline).

Causality: the scheduler sees only what `observe()` returns (delayed reports, OLLA offsets, ACK history, queue
state). Realised fading, LoS state and outcome uniforms are private. Common random numbers: all randomness is drawn
from the seed per (block, UAV) before the run, so two policies with the same seed face the same channel; a block
outcome is u < 1 - BLER(SINR), monotone in SINR.
"""
import collections
import dataclasses
import math

import numpy as np

# LTE 4-bit CQI table (3GPP TS 36.213 Tab. 7.2.3-1), identical to uav_semcom/env.py (ASSUMED ~10 % BLER thresholds).
CQI_EFF = np.array((0.1523, 0.2344, 0.3770, 0.6016, 0.8770, 1.1758, 1.4766, 1.9141, 2.4063, 2.7305, 3.3223, 3.9023,
                    4.5234, 5.1152, 5.5547))
CQI_THR_DB = np.array((-6.7, -4.7, -2.3, 0.2, 2.4, 4.3, 5.9, 8.1, 10.3, 11.7, 14.1, 16.3, 18.7, 21.0, 22.7))


def bler(sinr_db, i, target=0.1, slope=2.4):
    """block error probability of CQI i at sinr_db (= target at the CQI threshold); env_la.bler."""
    x = min(max(slope * (sinr_db - CQI_THR_DB[i]), -700.0), 700.0)
    return 1.0 / (1.0 + (1.0 - target) / target * math.exp(x))


def cqi_for(est_db):
    """highest CQI index whose threshold <= est_db (the lowest one if none); env_la.cqi_for."""
    return max(int(np.searchsorted(CQI_THR_DB, est_db, side="right")) - 1, 0)


DEFAULT = dict(
    K=5, M=2, B_total=1e6, fc=2.4e9, noise_dbm_hz=-174.0, nf_db=7.0, p_tx=0.2,
    bs=(0.0, 0.0, 25.0), rician_k_db=10.0, los_a=9.61, los_b=0.16, eta_los_db=1.0, eta_nlos_db=20.0,
    tb=0.01, frame_s=0.5, fb_delay_blocks=1, cqi_sigma=1.0, cqi_bias=0.0, bler_target=0.1, slope=2.4,
    olla_step=0.5, olla_max=10.0, los_corr_m=30.0, header_bits=48,
)


@dataclasses.dataclass
class Message:
    mid: int
    src: int
    bits: int                 # payload bits (serialised); header_bits are added by the link
    t_created: float
    expiry: float             # absolute time after which the message is useless and dropped
    meta: dict = dataclasses.field(default_factory=dict)
    sent: int = 0             # payload bits committed (ACKed)
    hdr: int = 0              # header bits committed (ACKed)
    t_delivered: float = None
    status: str = "queued"    # queued | delivered | expired | cancelled


class Uplink:
    """event-free block loop. Usage per frame f: set_positions(f, pos) -> submit(msgs, channels, t_decision, latency)
    -> run_frame(f). Delivered / expired messages accumulate in self.log."""

    def __init__(self, cfg=None, seed=0, n_frames=20, frame_times=None):
        """frame_times: absolute start time (s) of each frame and the end of the last one (len n_frames + 1); UAV3D
        frame steps are irregular (0.1-1.55 s; reconstructed time axis). Default: uniform steps of cfg frame_s."""
        c = dict(DEFAULT, **(cfg or {}))
        self.c = c
        self.K = c["K"]
        if frame_times is None:
            frame_times = [f * c["frame_s"] for f in range(n_frames + 1)]
        assert len(frame_times) == n_frames + 1 and all(b > a for a, b in zip(frame_times, frame_times[1:]))
        self.frame_times = list(frame_times)
        self.frame_block = [int(round(t / c["tb"])) for t in frame_times]   # block index at each frame start
        nb = self.frame_block[-1] + 1
        rng = np.random.default_rng(seed)
        # common random numbers, drawn once: outcome uniforms, Rician / Rayleigh fading, CQI noise, LoS innovations
        self.u_out = rng.random((nb, self.K))
        self.f_n = rng.standard_normal((nb, self.K, 2))
        self.f_e = rng.exponential(1.0, (nb, self.K))
        self.cqi_n = rng.standard_normal((nb, self.K))
        self.los_e = rng.standard_normal((n_frames + 1, self.K))
        self.n_frames = n_frames
        self.noise = 10 ** ((c["noise_dbm_hz"] + c["nf_db"] - 30) / 10) * c["B_total"] / c["M"]
        self.pos = np.zeros((self.K, 3))
        self.prev_pos = None
        self.z = self.los_e[0].copy()            # latent LoS process
        self.los = np.zeros(self.K, bool)
        self.queue = [collections.deque() for _ in range(self.K)]
        self.chan = [None] * self.K              # active channel assignment
        self.pending = []                        # (activation block, queues, channels)
        self.olla = np.zeros(self.K)
        self.meas = [collections.deque(maxlen=64) for _ in range(self.K)]   # (block, SINR dB) measured
        self.ack_hist = [collections.deque(maxlen=50) for _ in range(self.K)]
        self.log = []                            # finished messages
        self.acct = dict(air_s=np.zeros(self.K), tx_bits=np.zeros(self.K), good_bits=np.zeros(self.K),
                         blocks=np.zeros(self.K, int), nacks=np.zeros(self.K, int), header_bits=np.zeros(self.K))
        self.block = 0

    # ---------- channel (private) ----------
    def _gains(self, k):
        c = self.c
        bs = np.asarray(c["bs"], float)
        d3 = max(float(np.linalg.norm(self.pos[k] - bs)), 1.0)
        dh = max(float(np.linalg.norm(self.pos[k, :2] - bs[:2])), 1e-3)
        theta = math.degrees(math.atan2(self.pos[k, 2] - bs[2], dh))
        p_los = 1.0 / (1 + c["los_a"] * math.exp(-c["los_b"] * (theta - c["los_a"])))
        fspl = 20 * math.log10(d3) + 20 * math.log10(c["fc"]) - 147.55
        return p_los, 10 ** (-(fspl + c["eta_los_db"]) / 10), 10 ** (-(fspl + c["eta_nlos_db"]) / 10)

    def _gain(self, k, b):
        p_los, g_l, g_n = self._gains(k)
        if self.los[k]:
            kf = 10 ** (self.c["rician_k_db"] / 10)
            n = self.f_n[b, k]
            h = math.sqrt(kf / (kf + 1)) + math.sqrt(1 / (kf + 1)) * complex(n[0], n[1]) / math.sqrt(2)
            return g_l * abs(h) ** 2
        return g_n * self.f_e[b, k]

    def stat_snr_db(self, k):
        """statistical (expected-gain) SNR at the current position: causal, used before any report exists."""
        p_los, g_l, g_n = self._gains(k)
        return 10 * math.log10(self.c["p_tx"] * (p_los * g_l + (1 - p_los) * g_n) / self.noise)

    # ---------- frame interface ----------
    def set_positions(self, f, pos):
        """UAV positions (K x 3, metres, same frame as cfg bs) for frame f; updates the LoS process."""
        pos = np.asarray(pos, float)
        if self.prev_pos is not None and self.c["los_corr_m"] > 0:
            d = np.linalg.norm(pos - self.prev_pos, axis=1)
            rho = np.exp(-d / self.c["los_corr_m"])
            self.z = rho * self.z + np.sqrt(1 - rho ** 2) * self.los_e[min(f, self.n_frames)]
        elif self.prev_pos is not None:
            self.z = self.los_e[min(f, self.n_frames)].copy()
        self.pos = pos
        self.prev_pos = pos.copy()
        phi = 0.5 * (1 + np.vectorize(math.erf)(self.z / math.sqrt(2)))
        self.los = np.array([phi[k] < self._gains(k)[0] for k in range(self.K)])

    def submit(self, queues, channels, t_decision, latency_s=0.0):
        """new per-UAV ordered queues (lists of Message, replacing the old queues: messages left out are cancelled) and
        channel assignment (list of channel index or None), effective at the first block boundary >= t + latency."""
        b_act = int(math.ceil(round((t_decision + latency_s) / self.c["tb"], 9)))
        self.pending.append((b_act, [list(q) for q in queues], list(channels)))

    def observe(self):
        """causal scheduler view: per UAV (report SINR dB or statistical SNR, report age in blocks, OLLA offset,
        NACK rate of the last 10 blocks, queued bits)."""
        out = []
        for k in range(self.K):
            r = self._report(k, self.block)
            age = None if r is None else self.block - r[0]
            sinr = self.stat_snr_db(k) if r is None else r[1]
            h = list(self.ack_hist[k])[-10:]
            out.append(dict(report_db=sinr, report_age=age, olla=float(self.olla[k]),
                            nack10=float(np.mean(h)) if h else 0.0,
                            queued_bits=sum(m.bits - m.sent for m in self.queue[k])))
        return out

    def expected_block_bits(self, k):
        """causal expected goodput (bits) of one block for UAV k at the MCS it would choose now."""
        i = self._mcs(k, self.block)
        r = self._report(k, self.block)
        est = (self.stat_snr_db(k) if r is None else r[1]) - self.olla[k]
        return CQI_EFF[i] * self.c["B_total"] / self.c["M"] * self.c["tb"] * (1 - bler(est, i, self.c["bler_target"], self.c["slope"]))

    def _report(self, k, b):
        for m in reversed(self.meas[k]):
            if m[0] <= b - 1 - self.c["fb_delay_blocks"]:
                return m
        return None

    def _mcs(self, k, b):
        r = self._report(k, b)
        est = self.stat_snr_db(k) if r is None else r[1]
        return cqi_for(est - self.olla[k])

    def _activate(self, b):
        keep = []
        for (ba, qs, ch) in self.pending:
            if ba <= b:
                for k in range(self.K):
                    new_ids = {m.mid for m in qs[k]}
                    for m in self.queue[k]:
                        if m.mid not in new_ids and m.status == "queued":
                            m.status = "cancelled"
                            self.log.append(m)
                    self.queue[k] = collections.deque(qs[k])
                self.chan = ch
            else:
                keep.append((ba, qs, ch))
        self.pending = keep

    def run_frame(self, f):
        """simulate the blocks of frame f; returns the messages finished (delivered / expired) during it."""
        c = self.c
        n0 = len(self.log)
        b_end = self.frame_block[f + 1]
        cap_hz = c["B_total"] / c["M"]
        while self.block < b_end:
            b = self.block
            t0, t1 = b * c["tb"], (b + 1) * c["tb"]
            self._activate(b)
            for k in range(self.K):                       # expiry at block start
                for m in list(self.queue[k]):
                    if m.expiry <= t0:
                        self.queue[k].remove(m)
                        m.status = "expired"
                        self.log.append(m)
            tx = [k for k in range(self.K) if self.chan[k] is not None and self.queue[k]]
            rx_pow = {k: c["p_tx"] * self._gain(k, b) for k in tx}
            for k in tx:
                interf = sum(rx_pow[j] for j in tx if j != k and self.chan[j] == self.chan[k])
                sinr_db = 10 * math.log10(rx_pow[k] / (self.noise + interf))
                i = self._mcs(k, b)
                cap = int(CQI_EFF[i] * cap_hz * c["tb"])
                ok = self.u_out[b, k] < 1.0 - bler(sinr_db, i, c["bler_target"], c["slope"])
                # fill the codeword with head-of-queue fragments (header bits first, charged once per message)
                room, frags = cap, []
                for m in self.queue[k]:
                    if room <= 0:
                        break
                    hneed = c["header_bits"] - m.hdr
                    take = min(m.bits - m.sent + hneed, room)
                    frags.append((m, take, hneed))
                    room -= take
                used = cap - room
                self.acct["air_s"][k] += c["tb"]
                self.acct["tx_bits"][k] += used
                self.acct["blocks"][k] += 1
                if ok:
                    for m, take, hneed in frags:
                        hb = min(take, hneed)
                        self.acct["header_bits"][k] += hb
                        m.hdr += hb
                        m.sent += take - hb
                        self.acct["good_bits"][k] += take - hb
                        if m.sent >= m.bits:
                            m.t_delivered = t1
                            m.status = "delivered"
                            self.queue[k].remove(m)
                            self.log.append(m)
                else:
                    self.acct["nacks"][k] += 1
                # feedback: ACK / NACK -> OLLA; SINR measurement (with report error) -> delayed CQI
                d = c["olla_step"] if not ok else -c["olla_step"] * c["bler_target"] / (1 - c["bler_target"])
                self.olla[k] = min(max(self.olla[k] + d, -c["olla_max"]), c["olla_max"])
                self.ack_hist[k].append(0 if ok else 1)
                self.meas[k].append((b, sinr_db + c["cqi_bias"] + c["cqi_sigma"] * self.cqi_n[b, k]))
            self.block += 1
        return self.log[n0:]


class Ledger:
    """receiver-side causal ledger: messages become usable at t_delivered, in any order (out-of-order arrival allowed;
    each carries its creation time t_created)."""

    def __init__(self):
        self.items = []

    def add(self, msgs):
        self.items.extend(m for m in msgs if m.status == "delivered")

    def available(self, t):
        """messages delivered at or before t, sorted by delivery time (ties: creation time)."""
        return sorted((m for m in self.items if m.t_delivered <= t + 1e-12), key=lambda m: (m.t_delivered, m.t_created))
