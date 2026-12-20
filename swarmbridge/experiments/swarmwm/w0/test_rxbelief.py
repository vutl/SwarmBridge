"""Tests of the sender-side receiver-state belief (rxbelief.py): causality, ACK logic, feedback timing and bits."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rxbelief as RB  # noqa: E402

T = np.arange(20) * 0.5
V = lambda model, age, sp, s0: max(0.0, 1.0 - age / 3.0)  # noqa: E731


def test_delay_matches_planning2():
    import planning2 as P2
    for a in [(0, 3, 1, 2), (7, 0, 4, 0), (123, 19, 2, 3)]:
        assert RB.delay(*a) == P2.delay_actual(*a)


def test_future_sends_ignored():
    log = [(5, 1, 7, 6, 2.5), (6, 1, 8, 6, 3.0), (9, 2, 3, 9, 4.5)]
    kn = RB.known_packets(log, 1, 6, 0)
    assert [x[0] for x in kn] == [5]          # sent_f >= f never known


def test_own_ack_logic():
    # own packet sent at 4, due 5: ACK known at 6 -> p_arr 1 at f = 6; at f = 5 unknown (d_min = 1 -> 1/2)
    log = [(4, 1, 7, 5, 2.0)]
    assert RB.known_packets(log, 1, 6, 0)[0][5] == 1.0
    assert abs(RB.known_packets(log, 1, 5, 0)[0][5] - 0.5) < 1e-12
    # due 6 (delay 2) at f = 6: not ACKed, d_min = 2 -> arrives now with certainty
    log = [(4, 1, 7, 6, 2.0)]
    assert RB.known_packets(log, 1, 6, 0)[0][5] == 1.0


def test_other_senders_due_not_read():
    """the result for another sender's packet must not depend on its due (privileged at s)."""
    seed = 3
    for sf in range(10):
        for f in range(sf + 1, sf + 4):
            a = RB.known_packets([(sf, 2, 5, sf, 1.0)], 1, f, seed)
            b = RB.known_packets([(sf, 2, 5, sf + 2, 1.0)], 1, f, seed)
            assert a == b
            heard = sf + RB.delay(seed, sf, 2, 1) <= f
            assert len(a) == int(heard)
            if heard:
                assert abs(a[0][5] - min(1.0, (f - sf + 1) / 3)) < 1e-12


def test_belief_feats_prefix_causal():
    """features at f are unchanged when sends at frames >= f are appended to the log."""
    p, v, var = np.array([10.0, 5.0]), np.array([1.0, 0.0]), np.array([0.2, 0.2])
    cont = {(1, 7, 3): (np.array([9.0, 5.0]), np.array([1.0, 0.0]), np.array([0.3, 0.3]), T[3]),
            (2, 4, 4): (np.array([10.5, 5.0]), np.array([0.0, 0.0]), np.array([0.3, 0.3]), T[4]),
            (2, 4, 6): (np.array([10.5, 5.0]), np.array([0.0, 0.0]), np.array([0.3, 0.3]), T[6]),
            (1, 7, 7): (np.array([10.0, 5.0]), np.array([1.0, 0.0]), np.array([0.3, 0.3]), T[7])}
    log = [(3, 1, 7, 4, T[3]), (4, 2, 4, 5, T[4])]
    log2 = log + [(6, 2, 4, 7, T[6]), (7, 1, 7, 8, T[7])]
    pose = ([0.0, 0.0, 64.0], [5.0, 5.0, 64.0])
    f = 6
    a = RB.belief_feats((1, 7), p, v, var, f, T, RB.known_packets(log, 1, f, 0), cont, pose, V, 3.0)
    b = RB.belief_feats((1, 7), p, v, var, f, T, RB.known_packets(log2, 1, f, 0), cont, pose, V, 3.0)
    assert a == b
    assert len(a) == len(RB.F_BELIEF)
    d = dict(zip(RB.F_BELIEF, a))
    assert d["ab_pv_own"] == 1.0              # own packet sent at 3, ACKed at 5
    assert d["geo_dz"] == 64.0


def test_belief_no_packets():
    p, v, var = np.array([0.0, 0.0]), np.zeros(2), np.array([0.2, 0.2])
    d = dict(zip(RB.F_BELIEF, RB.belief_feats((0, 1), p, v, var, 5, T, [], {}, None, V, 3.0)))
    assert d["ab_pv"] == 0.0 and d["ab_age"] == RB.NO_ACK and d["ab_infl"] == 0.0 and d["ov_n2"] == 0.0
    assert np.isnan(d["geo_dr"])


def test_digest_timing():
    # digest of frame fd is available at f iff fd <= f - D_FB, newest multiple of T_fb
    for T_fb in (1, 2, 4):
        for f in range(20):
            fd = RB.digest_frame(f, T_fb, 1)
            if f < 1:
                assert fd is None
            else:
                assert fd % T_fb == 0 and fd <= f - 1 and fd + T_fb > f - 1


def test_digest_bits_and_quantisation():
    assert RB.digest_bits(0, 28) == RB.FB_HEADER
    assert RB.digest_bits(10, 36) == RB.FB_HEADER + 360
    dg = RB.digest([(np.array([1.3, 2.6]), np.array([0.1, 0.1]), 0.9)], 1, 1.0)
    assert np.allclose(dg[0][0], [1.0, 3.0]) and dg[0][3] == 1.0
    fb = RB.fb_feats(np.array([1.0, 3.0]), np.array([0.1, 0.1]), dg, 5, 4, lambda e: 0.5)
    assert len(fb) == len(RB.F_FB1) and fb[1] == 0.0 and fb[-1] == 1.0


def test_channel_uses_revealed_delay_only():
    # own packets: (sent 1, due 3) ACKed at f=6 reveals delay 2; (sent 5, due 6) unACKed at f=6 reveals nothing
    log = [(1, 1, 7, 3, T[1]), (5, 1, 8, 6, T[5])]
    kn = RB.known_packets(log, 1, 6, 0)
    assert kn[0][7] == 2.0 and np.isnan(kn[1][7])
    cont = {(1, 7, 1): (np.zeros(2), np.zeros(2), np.full(2, 0.2), T[1]),
            (1, 8, 5): (np.ones(2) * 50, np.zeros(2), np.full(2, 0.2), T[5])}
    d = dict(zip(RB.F_BELIEF, RB.belief_feats((1, 9), np.ones(2) * 90, np.zeros(2), np.full(2, 0.2), 6, T, kn, cont,
                                              None, V, 3.0)))
    assert d["ch_dmean"] == 2.0 and d["ch_unack"] == 1.0    # only the frame-5 packet is recent (f - 4 = 2)
