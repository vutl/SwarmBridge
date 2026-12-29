"""Checks of the ETSI-style baseline (etsi_rule.py). pytest."""
from types import SimpleNamespace

import numpy as np

import etsi_rule as E

V = np.array([10.0, 0.0])


def test_terms_and_conditions():
    a = np.array([0.0, 0.0])
    ok, z = E.score(0.9, (a, V), (a + [4.0, 0], V), 0.5)               # exactly 4 m: not selected, terms 0.5 (4 of 8 m) and time
    assert not ok and np.isclose(z, 0.9 + 0.5 + (0.5 - 0.1) / 0.9)
    assert E.score(0.9, (a, V), (a + [4.01, 0], V), 0.5)[0]
    assert E.score(0.9, (a, V), (a, V * 1.06), 0.5)[0] and not E.score(0.9, (a, V), (a, V * 1.04), 0.5)[0]      # 0.6 and 0.4 m/s
    rot = lambda d: np.array([np.cos(np.radians(d)), np.sin(np.radians(d))]) * 10
    ok, z = E.score(0.9, (a, V), (a, rot(6)), 0.1)
    assert ok and np.isclose(z, 0.9 + 6 / 8, atol=1e-6) and not E.score(0.9, (a, V), (a, rot(3)), 0.1)[0]
    assert E.score(0.9, (a, V), (a, V), 1.0)[0] and np.isclose(E.score(0.9, (a, V), (a, V), 5.0)[1], 1.9)
    assert not E.score(0.2, None, (a, V), 0)[0] and E.score(0.21, None, (a, V), 0) == (True, 4.21)
    assert np.isclose(E.score(1.0, (a, V), (a + 100, -V * 2), 9)[1], 5.0)


def scene():
    pos = {(1, 7): lambda f: np.array([2.0 * f, 0.0]), (2, 8): lambda f: np.array([0.0, 6.0 * f])}
    vel = {(1, 7): np.array([4.0, 0.0]), (2, 8): np.array([0.0, 12.0])}
    return SimpleNamespace(name="scene_0003", T=np.arange(24) * 0.5, objt_msg=lambda s, t, f: (pos[(s, t)](f), vel[(s, t)], np.ones(2)))


def fc(r1=0.9, r2=0.8):
    return SimpleNamespace(cands=[[((1, 7), 96, r1), ((2, 8), 96, r2)]])


def test_action_uses_sender_log_only():
    s = scene()
    assert E.action(s, fc(), [], 0, 0)[0] == (1, 7)                     # both new: higher quality first
    assert E.action(s, fc(), [(0, 1, 7, 99, 0.0)], 0, 1)[0] == (2, 8)   # new object before a sent one; arrival time (99) not used
    log = [(0, 1, 7, 1, 0.0), (1, 2, 8, 2, 0.5)]
    assert E.action(s, fc(), log, 0, 2)[0] == (1, 7)                    # 4 m in 1 s (.9 + .5 + 1) before 6 m in 0.5 s (.8 + .75 + .44)
    assert E.action(s, fc(), [(1, 1, 7, 2, 0.5), (1, 2, 8, 2, 0.5)], 0, 2)[0] == (2, 8)      # object 7 moved 2 m only: not selected
    assert E.action(s, fc(0.1, 0.1), [], 0, 0) is None                  # below the quality threshold
    assert E.action(SimpleNamespace(**vars(s)), SimpleNamespace(cands=[[]]), [], 0, 0) is None


def test_rate_control():
    s = scene()
    assert E.action(s, fc(), [], 0, 0, thr=4.89)[0] == (1, 7) and E.action(s, fc(), [], 0, 0, thr=4.91) is None
    n = [E.action(s, fc(), [], r, f, q=0.3) is not None for r in range(200) for f in range(24)]
    assert abs(np.mean(n) - 0.3) < 0.03


def test_hook_in_a5policy():
    import a5policy
    s = scene()
    assert a5policy.action(s, fc(), {}, [], [], 0, 0, "etsi", 0.0, None)[0] == (1, 7)
    assert a5policy.action(s, fc(), {}, [], [], 0, 0, "etsi", 4.95, None) is None
