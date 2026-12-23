"""Tests of prm_data helpers: pose extrapolation, causality of the inputs, coverage / send targets."""
import math
from types import SimpleNamespace

import numpy as np

import prm_data as PD


def _poses(n=10):
    # UAV i flies along x at 5 m / frame from (100 i, 0, 60 + i)
    return [[[100.0 * i + 5.0 * f, 0.0, 60.0 + i] for i in range(5)] for f in range(n)]


def test_extrap_pose_variants():
    P = _poses()
    assert np.allclose(PD.extrap_pose(P, 4, 1, 3, "pred"), [100 + 5 * 7, 0, 61])
    assert np.allclose(PD.extrap_pose(P, 4, 1, 3, "now"), [100 + 5 * 4, 0, 61])
    assert np.allclose(PD.extrap_pose(P, 4, 1, 3, "stale1"), [100 + 5 * 7, 0, 61])   # linear motion: same as pred
    assert np.allclose(PD.extrap_pose(P, 4, 1, 3, "plan"), P[7][1])
    assert np.allclose(PD.extrap_pose(P, 4, 1, 0, "pred"), P[4][1])
    assert np.allclose(PD.extrap_pose(P, 0, 1, 2, "pred"), P[0][1])                  # no history: held


def _scene(T):
    key = (0, 7, 2)
    G = 66
    off = np.zeros((1, G, 2), np.float32)
    off[0, :, 0] = np.arange(G) * 0.1 * 2.0                    # 2 m/s along x
    return SimpleNamespace(T=T, lastdet=[{f: ({7: key} if f >= 2 else {}) for f in range(len(T))}] + [{}] * 4,
                           kfstate={key: (np.array([10.0, 0.0, 2.0, 0.0]), np.eye(4), 3)}, key_idx={key: 0},
                           off=off, sc=np.ones((1, G, 2), np.float32))


def test_inputs_causal_and_forecast():
    T = np.arange(10) * 0.5
    sc = _scene(T)
    P = _poses()
    X = PD.input_row(sc, P, 0, 7, 1, 4, "R0", 0.5)
    poisoned = [fr if g <= 4 else [[1e9, 1e9, 1e9]] * 5 for g, fr in enumerate(P)]
    Xp = PD.input_row(sc, poisoned, 0, 7, 1, 4, "R0", 0.5)
    for vi, var in enumerate(PD.VARIANTS):
        if var == "plan":
            assert not np.allclose(np.nan_to_num(X[vi]), np.nan_to_num(Xp[vi]))
        else:
            assert np.allclose(X[vi], Xp[vi], equal_nan=True), var        # never reads poses after f
    # forecast at k = 2 (1 s): last det at frame 2, dt0 = 1 s -> 2 s ahead of the snapshot = 10 + 4 = 14 m along x
    j = PD.K.index(2)
    d_r = X[PD.VARIANTS.index("pred"), j, PD.IN_K.index("d_r")]
    assert math.isclose(d_r, math.hypot(14.0 - (100 + 5 * 6), 0.0), rel_tol=1e-5)
    assert math.isclose(X[0, j, PD.IN_K.index("p_arr")], 1.0)              # R0: delay <= 2 -> arrived by k = 2
    assert math.isclose(X[0, PD.K.index(0), PD.IN_K.index("p_arr")], 1 / 3, rel_tol=1e-6)


def test_covers_and_send():
    g = np.array([0.0, 0.0])
    assert PD.covers([[1.0, 1.0]], g) and not PD.covers([[3.0, 0.0]], g) and not PD.covers([], g)
    T = np.arange(10) * 0.5
    pkt = (np.array([-1.0, 0.0]), np.array([1.0, 0.0]), 0.5)             # sent at t = 0.5 s
    assert PD.send_covers(pkt, 2, 3, T, g, 5.0)                           # age 1 s -> at 0.0
    assert not PD.send_covers(pkt, 4, 3, T, g, 5.0)                       # not yet arrived
    assert not PD.send_covers(pkt, None, 3, T, g, 5.0)                    # lost
    assert not PD.send_covers(pkt, 2, 9, T, g, 1.0)                       # beyond memory


def test_p_arrive_regimes():
    assert math.isclose(PD.p_arrive(1, "R0"), 2 / 3)
    assert math.isclose(PD.p_arrive(6, "Li30"), 0.7)
    assert math.isclose(PD.p_arrive(0, "D4"), 0.2)


def test_prm_arm_parse_and_design():
    import planning3 as P3
    import prm_policy as PP
    cfg = P3.parse("a5-prm_PRM-T0.2265-Rc0.1-CHR0-Vack")
    assert cfg["mode"] == "a5" and cfg["rule"] == "prm_PRM" and cfg["ch"] == "R0" and cfg["view"] == "ack"
    assert abs(cfg["thr"] - 0.2265) < 1e-12
    S, AB, G, Z = np.ones((3, 4)), 2 * np.ones((3, 2)), 3 * np.ones((3, 5)), 4 * np.ones((3, 6))
    assert PP.design(S, AB, G, Z, "PRM").shape == (3, 10)
    assert PP.design(S, AB, G, None, "PRMg").shape == (3, 9)
    assert PP.design(S, AB, G, Z, "ABPRM").shape == (3, 12)
    assert len(PP.zcols()) == len(PP.TARGETS) * len(PD.K)
