"""Tests for the coverage2 codec and fusion. Run: python -I test_coverage2.py (or pytest)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coverage2 as C2  # noqa: E402


def test_roundtrip_and_bits():
    rng = np.random.default_rng(0)
    items = []
    for k in range(40):
        p = rng.uniform(-800, 800, 2)
        v = rng.uniform(-20, 20, 2)
        s = rng.uniform(0.06, 8.0, 2)
        items.append(("upd", 300 + k, p, v, s))
    items.append(("del", 511))
    data, nb = C2.encode(3, 123456, items)
    assert nb == C2.HDR_BITS + 40 * 66 + 10, nb
    assert len(data) == (nb + 7) // 8
    sender, t, dec = C2.decode(data, nb, 123456 + 400)
    assert sender == 3 and abs(t - 123.456) < 1e-9
    for a, b in zip(items[:-1], dec[:-1]):
        assert b[1] == a[1] % 512
        assert np.all(np.abs(b[2] - a[2]) <= C2.P_STEP / 2 + 1e-9)
        assert np.all(np.abs(b[3] - a[3]) <= C2.V_STEP / 2 + 1e-9)
        assert np.all(np.abs(np.log2(b[4] / a[4])) <= 0.25 + 1e-9)       # half-octave grid -> <= quarter octave
    assert dec[-1] == ("del", 511)


def test_timestamp_wrap():
    # sender time just before a 65.536 s wrap, received after it
    t_send = 65536 * 3 - 200
    data, nb = C2.encode(0, t_send, [])
    _, t, _ = C2.decode(data, nb, t_send + 900)
    assert abs(t * 1000 - t_send) < 1e-6


def test_clipping():
    data, nb = C2.encode(1, 0, [("upd", 1, np.array([5000.0, -5000.0]), np.array([99.0, -99.0]), np.array([1e-9, 1e9]))])
    _, _, dec = C2.decode(data, nb, 0)
    _, _, p, v, s = dec[0]
    assert p[0] < 820 and p[1] >= -819.2 and abs(v[0]) <= 25.6 and abs(v[1]) <= 25.6 and s[0] >= 0.05


def test_fusion_assoc():
    own = [(np.array([0.0, 0.0]), np.array([0.25, 0.25]))]
    recv = [(np.array([0.3, 0.0]), np.array([0.25, 0.25])), (np.array([50.0, 0.0]), np.array([1.0, 1.0])),
            (np.array([50.5, 0.0]), np.array([1.0, 1.0]))]
    out = C2.fuse_sets(own, recv, "assoc")
    assert len(out) == 2                      # near duplicate fused with own; the two far ones fused together


def test_fusion_multi_sender_same_car():
    own = [(np.array([0.0, 0.0]), np.array([0.25, 0.25]))]
    recv = [(np.array([0.2 * k, 0.1]), np.array([0.3, 0.3]), k) for k in range(1, 5)]      # 4 senders, same car
    assert len(C2.fuse_sets(own, recv, "assoc")) == 1
    recv2 = [(np.array([0.0, 0.0]), np.array([0.3, 0.3]), 1), (np.array([1.0, 0.0]), np.array([0.3, 0.3]), 1)]
    assert len(C2.fuse_sets([], recv2, "assoc")) == 2                                   # one sender: two distinct cars


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
