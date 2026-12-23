"""Tests of the 23/12 information-access controls (chan_ctl.py, planning3 tokens, stat_sens TOST)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chan_ctl as CC  # noqa: E402


def _poses(n=12):
    # UAV i moves +5 m per frame in x, from x = 10 i; frame times 0.5 s apart except one irregular gap
    T = np.cumsum([0.0] + [0.5] * 5 + [0.7] + [0.5] * (n - 7))
    return [[[10.0 * i + 10.0 * T[f], 0.0, 60.0] for i in range(5)] for f in range(n)], T


def test_pose_views():
    P, T = _poses()
    assert CC.pose_view(P, T, 7, 2, None) == P[7][2]
    assert CC.pose_view(P, T, 7, 2, "s1") == P[6][2]
    assert CC.pose_view(P, T, 7, 2, "s2") == P[5][2]
    assert CC.pose_view(P, T, 7, 2, "h4") == P[4][2]
    assert CC.pose_view(P, T, 1, 2, "s3") == P[0][2]                       # clipped at frame 0
    # constant-velocity extrapolation is exact for linear motion in time, also over the irregular gap
    for m in ("v1", "v2", "w2", "w4"):
        assert np.allclose(CC.pose_view(P, T, 9, 3, m), P[9][3]), m
    P[6][1] = None
    assert CC.pose_view(P, T, 7, 1, "s1") == P[7][1]                       # missing pose -> exact


def test_pose_bits():
    assert CC.pose_bits_per_frame(None) == 64 and CC.pose_bits_per_frame(None, unicast=True) == 320
    assert CC.pose_bits_per_frame("s2") == 64 and CC.pose_bits_per_frame("v1") == 64
    assert CC.pose_bits_per_frame("h4") == 16 and CC.pose_bits_per_frame("w2") == 32
    assert CC.pose_bits_per_frame("h4", unicast=True) == 80


def test_parse_tokens_and_existing_arms():
    import planning3 as P3
    for arm in ("q3u-T9.21-Rc0.1", "greedy-objt-L0-Rc0.1-Osn7", "rand-P0.3-Rc0.1-CHLb30-Vack",
                "a5-rxb_SAB-T0.65763-Rc0.1-CHLi30-Vack", "q3uc-T25-Rc0.1-CHLb30"):
        c = P3.parse(arm)
        assert "ownv" not in c and "pose" not in c
    c = P3.parse("q3u-T9.21-Rc0.1-CHLb30-SLG")
    assert c["ownv"] == "SLG" and c["ch"] == "Lb30" and c["thr"] == 9.21
    c = P3.parse("a5-rxb_SG-T0.3-Rc0.1-CHR0-Vack-POw4")
    assert c["pose"] == "w4" and c["view"] == "ack"
    assert P3.parse("greedy-objt-L0-Rc0.1-Osn7-CHR0-SL0")["ownv"] == "SL0"
    for bad in ("q3u-T9.21-Rc0.1-SL0", "a5-rxb_SG-T0.3-Rc0.1-POs1", "q3u-T9.21-Rc0.1-CHR0-POx1"):
        with pytest.raises(ValueError):
            P3.parse(bad)


def test_tost():
    import stat_sens as SS
    rng = np.random.default_rng(0)
    d = rng.normal(0.0, 0.0002, 4000)
    t = SS.tost(d)
    assert t["eq_0.0005"] and t["eq_0.001"] and t["eq_0.002"]
    t = SS.tost(rng.normal(0.0008, 0.0002, 4000))
    assert not t["eq_0.0005"] and not t["eq_0.001"] and t["eq_0.002"]
