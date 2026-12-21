"""Tests for chan.py (channel regimes, channel-regimes-design.md)."""
import numpy as np

import chan as CH


def _delay_actual(seed, frame, sender, receiver):          # = planning2.delay_actual (not imported: heavy stack)
    return int(np.random.default_rng((seed, frame, sender, receiver, 913)).integers(0, 3))


def test_r0_equals_legacy_delay_and_no_loss():
    reg = CH.regime("R0")
    assert reg.legacy and reg.timeout == 3
    for seed in range(3):
        for f in range(30):
            for s in range(5):
                for r in range(5):
                    lo, due, ack = CH.packet(reg, seed, f, s, r)
                    assert not lo and due == f + _delay_actual(seed, f, s, r) and ack == due + 1


def test_determinism_and_crn():
    for name in CH.REGIMES:
        reg = CH.regime(name)
        a = [CH.packet(reg, 7, f, 1, 3) for f in range(40)]
        b = [CH.packet(reg, 7, f, 1, 3) for f in range(40)]
        assert a == b
    # common delays across regimes with the same delay range (CRN): Li30 delivered packets have the R0 delay
    for f in range(40):
        lo, due, _ = CH.packet(CH.regime("Li30"), 5, f, 2, 0)
        if not lo:
            assert due == f + _delay_actual(5, f, 2, 0)


def test_iid_loss_rate():
    reg = CH.regime("Li30")
    x = [CH.lost(reg, seed, f, s, 0) for seed in range(40) for f in range(50) for s in range(1, 5)]
    assert abs(np.mean(x) - 0.3) < 0.03


def test_ge_stationary_loss_and_burst():
    for name, pi in (("Lb10", 0.1), ("Lb30", 0.3)):
        reg = CH.regime(name)
        runs, tot, n = [], 0, 0
        for seed in range(60):
            for s in range(1, 5):
                st = CH.ge_chain(seed, s, 0, reg.loss, reg.burst)
                tot += st.sum()
                n += len(st)
                k = 0
                for b in st:
                    if b:
                        k += 1
                    elif k:
                        runs.append(k)
                        k = 0
        assert abs(tot / n - pi) < 0.02, (name, tot / n)
        assert abs(np.mean(runs) - 4.0) < 0.4, (name, np.mean(runs))


def test_ack_impairment():
    reg = CH.regime("Li30A")
    acks = [CH.packet(reg, seed, f, 1, 0) for seed in range(30) for f in range(50)]
    deliv = [x for x in acks if not x[0]]
    lost_ack = np.mean([x[2] is None for x in deliv])
    assert abs(lost_ack - 0.3) < 0.04
    extra = [x[2] - x[1] - 1 for x in deliv if x[2] is not None]
    assert set(extra) == {0, 1, 2}
    assert max(x[2] - f for (x, f) in zip(acks, [f for seed in range(30) for f in range(50)]) if x[2] is not None) \
        <= reg.timeout


def test_p_held_noack_r0_matches_legacy():
    reg = CH.regime("R0")
    for dm in range(1, 6):
        legacy = 1.0 / (3 - dm) if 0 <= dm <= 2 else 0.0
        assert abs(CH.p_held_noack(dm, 0.0, reg) - legacy) < 1e-12


def test_p_held_noack_monte_carlo():
    reg = CH.regime("Lb30A")
    rng = np.random.default_rng(0)
    for dm in (1, 2, 3, 4, 5):
        hit = tot = 0
        for _ in range(60000):
            lo = rng.random() < 0.3
            d = rng.integers(0, 3)
            e = rng.integers(0, 3)
            al = rng.random() < 0.3
            ack = (not lo) and (not al) and d + 1 + e <= dm
            if ack:
                continue
            tot += 1
            hit += (not lo) and d <= dm
        assert abs(hit / tot - CH.p_held_noack(dm, 0.3, reg)) < 0.01


def test_known_packets_r0_equals_rxbelief():
    import rxbelief as RB
    reg = CH.regime("R0")
    seed, r = 3, 0
    log = []
    for f in range(12):
        for s in (1, 2):
            if (f + s) % 3 == 0:
                lo, due, ack = CH.packet(reg, seed, f, s, r)
                log.append((f, s, 10 + s, due, float(f)))
    for f in range(1, 14):
        for s in (1, 2):
            sub = [x for x in log if x[0] < f]
            a = RB.known_packets(sub, s, f, seed)
            for mode in ("true", "online"):
                b = CH.known_packets(sub, s, f, seed, reg, mode)
                assert len(a) == len(b)
                for x, y in zip(a, b):
                    assert x[:5] == y[:5] and x[6] == y[6]
                    # 'online' estimates the loss (Beta prior) even in R0, so only ACKed rows are exact there
                    assert abs(x[5] - y[5]) < 1e-12 or (mode == "online" and np.isnan(x[7]))
                    assert (np.isnan(x[7]) and np.isnan(y[7])) or x[7] == y[7]


def test_sender_view_legacy_equals_truth():
    import planning3 as P3
    reg = CH.regime("R0")
    seed, r = 1, 0
    sent, pending, table = [], [], {}
    for f in range(25):
        for view in ("ack", "opt"):
            vlog, infl, vtab = CH.sender_view(sent, f, reg, view)
            assert infl == [(s_, p) for due, s_, p in pending]
            assert list(vtab) == list(table) and all(vtab[k] == table[k] for k in table)
            truth = [(x[0], x[1], x[2], x[3], x[5][5]) for x in sent]
            for v, t in zip(vlog, truth):
                assert v[:3] == t[:3] and v[4] == t[4] and ((v[3] + 1 <= f) == (t[3] + 1 <= f))
        snd = 1 + f % 4
        pkt = (snd, f % 3, np.zeros(2), np.zeros(2), np.ones(2), float(f))
        lo, due, ack = CH.packet(reg, seed, f, snd, r)
        pending.append((due, f, pkt))
        sent.append((f, snd, f % 3, due, ack, pkt))
        table, _ = P3.arrive(table, [(d, p) for d, s_, p in pending], f)
        pending = [x for x in pending if x[0] > f]
