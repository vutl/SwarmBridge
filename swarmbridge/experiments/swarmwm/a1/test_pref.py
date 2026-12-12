"""Tests for PRef step 0 (pref.py). Plain runner:
    .venv\\Scripts\\python.exe swarmbridge\\experiments\\swarmwm\\a1\\test_pref.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pref as P  # noqa: E402


def test_data_crn_switch_rate_and_goals():
    d1 = P.make_data(np.arange(500), 0.06)
    d2 = P.make_data(np.arange(500), 0.06)
    assert np.array_equal(d1["gh"], d2["gh"]) and np.array_equal(d1["fwd_ok"], d2["fwd_ok"])
    rate = d1["sw"][:, 1:].mean()
    assert abs(rate - 0.06) < 0.006, rate
    assert not d1["sw"][:, 0].any()
    # consecutive versions differ; goals in range
    nver = d1["sw"].sum(1) + 1
    for m in range(200):
        g = d1["gh"][m, :nver[m]]
        assert (np.abs(np.diff(g, axis=0)).sum(1) > 0).all()
    assert d1["gh"].min() >= 0 and d1["gh"].max() < P.DIM
    # switch draws are shared across h (h' > h has a superset of switches)
    d3 = P.make_data(np.arange(500), 0.10)
    assert (d3["sw"] | ~d1["sw"]).all()


def test_links_match_channel_trace_and_loss_rate():
    d = P.make_data(np.arange(2000), 0.06, "R5b4")
    assert abs(1 - d["fwd_ok"].mean() - 0.3) < 0.02 and abs(1 - d["rev_ok"].mean() - 0.3) < 0.02
    ok, _ = P.draw_trace(P.REGIMES["R5b4"], 7, P.T, P.N)
    assert np.array_equal(d["fwd_ok"][7 * 3 + 0], ok[:, 1, 0]) and np.array_equal(d["rev_ok"][7 * 3 + 0], ok[:, 0, 1])


def test_greedy():
    p = np.array([[0, 0], [3, 3], [2, 5], [4, 4]])
    g = np.array([[2, 1], [3, 0], [0, 5], [4, 4]])
    assert np.array_equal(P.greedy(p, g), [[1, 0], [3, 2], [1, 5], [4, 4]])
    tie = P.greedy(np.array([[0, 0]]), np.array([[2, 2]]))
    assert np.array_equal(tie, [[1, 0]])


def test_reference_orderings_and_budget():
    d = P.make_data(np.arange(1000), 0.06, "R5b4")
    Jc = P.simulate(d, "REFC")["J"].mean()
    for arm, prm in [("nocomm", None), ("PER", 4), ("EoC", None), ("EoCR", 3), ("RF", 0.3), ("RFB", 0.3),
                     ("REFK", 0.3), ("REFKL", 0.3), ("REFU", None)]:
        o = P.simulate(d, arm, prm, K=2)
        assert o["J"].mean() <= Jc + 1e-12, arm
        if arm != "REFU":
            assert o["sends"].max() <= 2 + 1e-12, arm
    assert P.simulate(d, "nocomm")["sends"].max() == 0
    d0 = P.make_data(np.arange(300), 0.0, "R5b4")      # no switches: nocomm = REF-C
    assert np.allclose(P.simulate(d0, "nocomm")["J"], P.simulate(d0, "REFC")["J"])


def test_ideal_link_identities():
    d = P.make_data(np.arange(800), 0.08, "R1")
    eoc = P.simulate(d, "EoC", K=99)
    refk = P.simulate(d, "REFK", 0.5, K=99)
    rf = P.simulate(d, "RF", 0.5, K=99)
    assert np.allclose(eoc["J"], refk["J"]) and np.allclose(eoc["J"], rf["J"])
    assert np.allclose(eoc["sends"], refk["sends"])
    # stale exactly one step per switch on an ideal link with lag 1
    assert np.allclose(eoc["stale"] * P.T, d["sw"].sum(1).reshape(-1, 3).mean(1))


def test_filter_calibration_and_support():
    d = P.make_data(np.arange(3000), 0.08, "R5b4")
    for arm in ("RF", "RFB"):
        o = P.simulate(d, arm, 0.3, K=4, record=True)
        ps, ts = o["rec"]["p_stale"].ravel(), o["rec"]["true_stale"].ravel()
        assert o["rec"]["true_v_mass"].min() > 1e-6, arm            # true version never ruled out
        for lo, hi in [(0.05, 0.3), (0.3, 0.7), (0.7, 0.95)]:
            sel = (ps >= lo) & (ps < hi)
            if sel.sum() > 300:
                assert abs(ps[sel].mean() - ts[sel].mean()) < 0.03, (arm, lo, ps[sel].mean(), ts[sel].mean())
    o = P.simulate(d, "REFK", 0.3, K=4, record=True)
    assert np.array_equal(o["rec"]["p_stale"] > 0.5, o["rec"]["true_stale"])


def test_iid_filter_runs_and_behaviour_helps_knowledge():
    d = P.make_data(np.arange(1500), 0.08, "R3")
    a = P.simulate(d, "RF", 0.3, K=4, record=True)["rec"]
    b = P.simulate(d, "RFB", 0.3, K=4, record=True)["rec"]
    brier = lambda r: np.mean((r["p_stale"] - r["true_stale"]) ** 2)  # noqa: E731
    assert brier(b) <= brier(a) + 1e-9


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted((k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)):
        try:
            fn()
            print("PASS", name)
        except Exception as ex:  # noqa: BLE001
            fails += 1
            import traceback
            traceback.print_exc()
            print("FAIL", name, repr(ex))
    print(f"{fails} failed")
    sys.exit(1 if fails else 0)
