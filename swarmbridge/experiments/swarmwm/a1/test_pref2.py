"""Tests for PRef step 0b (pref2.py). Plain runner:
    .venv\\Scripts\\python.exe swarmbridge\\experiments\\swarmwm\\a1\\test_pref2.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pref2 as P  # noqa: E402


def test_mapping_and_data():
    # channel (a, 0) -> a - 1 (x), (a, 1) -> a + 1 (y); each (receiver, component) has exactly one sender
    owners = {(int(P.R_IDX[a, k]), k) for a in range(3) for k in range(2)}
    assert len(owners) == 6
    d1, d2 = P.make_data(np.arange(400), 0.06), P.make_data(np.arange(400), 0.06)
    assert np.array_equal(d1["gv"], d2["gv"]) and np.array_equal(d1["ok_ch"], d2["ok_ch"])
    assert abs(d1["sw"][..., 1:].mean() - 0.06) < 0.008
    nver = d1["sw"].sum(-1) + 1
    for e in range(100):
        for r in range(3):
            for k in range(2):
                g = d1["gv"][e, r, k, :nver[e, r, k]]
                assert (np.diff(g) != 0).all() and g.min() >= 0 and g.max() < 7


def test_orderings_budget_one_packet():
    d = P.make_data(np.arange(800), 0.06, "R5b4", 0.2)
    Jc = P.simulate(d, "REFC")["J"].mean()
    for arm, prm in [("nocomm", None), ("PER", 3), ("EoC", None), ("EoCR", 4), ("RF", 0.3), ("RFL", (0.3, 0.5)),
                     ("RFB", 0.3), ("REFK", 0.3), ("REFKL", 0.3), ("REFU", None)]:
        o = P.simulate(d, arm, prm, K=4)
        assert o["J"].mean() <= Jc + 1e-12, arm
        if arm != "REFU":
            assert o["sends"].max() <= 4 + 1e-12, arm
        else:
            assert np.allclose(o["sends"], P.T)                   # one packet per step
    d0 = P.make_data(np.arange(300), 0.0, "R5b4")
    assert np.allclose(P.simulate(d0, "nocomm")["J"], P.simulate(d0, "REFC")["J"])


def test_receipts_are_sparse_and_piggybacked():
    d = P.make_data(np.arange(500), 0.08, "R1")
    o = P.simulate(d, "EoC", K=3)
    # every receipt rides on a delivered packet of the partner channel; with K = 3 per sender, at most 3 per sender
    assert o["receipts"].max() * 2 <= 3 + 1e-9
    assert P.simulate(d, "nocomm")["receipts"].max() == 0


def test_ideal_link_identities():
    d = P.make_data(np.arange(600), 0.08, "R1")
    a = P.simulate(d, "EoC", K=99)
    b = P.simulate(d, "REFK", 0.5, K=99)
    assert np.allclose(a["J"], b["J"]) and np.allclose(a["sends"], b["sends"])


def test_filter_calibration_and_support():
    for eps in (0.0, 0.2):
        d = P.make_data(np.arange(2500), 0.08, "R5b4", eps)
        for arm in ("RF", "RFB"):
            o = P.simulate(d, arm, 0.3, K=6, record=True)
            r = o["rec"]
            assert r["true_v_mass"].min() > 1e-9, (eps, arm)
            ps, ts = r["p_stale"].ravel(), r["true_stale"].ravel()
            for lo, hi in [(0.05, 0.3), (0.3, 0.7), (0.7, 0.95)]:
                sel = (ps >= lo) & (ps < hi)
                if sel.sum() > 500:
                    # missing receipts are treated as uninformative (declared approximation): allow 0.05
                    assert abs(ps[sel].mean() - ts[sel].mean()) < 0.05, (eps, arm, lo, ps[sel].mean(), ts[sel].mean())
    d = P.make_data(np.arange(500), 0.08, "R5b4")
    r = P.simulate(d, "REFK", 0.3, K=6, record=True)["rec"]
    assert np.array_equal(r["p_stale"] > 0.5, r["true_stale"])


def test_behaviour_sharpens_knowledge():
    d = P.make_data(np.arange(1500), 0.08, "R3", 0.0)
    a = P.simulate(d, "RF", 0.3, K=6, record=True)["rec"]
    b = P.simulate(d, "RFB", 0.3, K=6, record=True)["rec"]
    brier = lambda r: np.mean((r["p_stale"] - r["true_stale"]) ** 2)  # noqa: E731
    assert brier(b) < brier(a)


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
