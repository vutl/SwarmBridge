"""Tests for PRef step 0c (pref3.py; PRef-mini tests in test_pref_mini.py). Plain runner:
    .venv\\Scripts\\python.exe swarmbridge\\experiments\\swarmwm\\a1\\test_pref3.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pref2 as P2  # noqa: E402
import pref3 as P  # noqa: E402


def test_reproduces_pref2_with_L0_product():
    P.ROUND = False
    try:
        _check_pref2()
    finally:
        P.ROUND = True


def _check_pref2():
    for reg, eps in (("R5b4", 0.0), ("R3", 0.2)):
        d2 = P2.make_data(np.arange(300), 0.06, reg, eps)
        d3 = P.make_data(np.arange(300), 0.06, reg, eps)
        for arm, prm in [("nocomm", None), ("REFC", None), ("PER", 3), ("EoC", None), ("EoCR", 4), ("RF", 0.2),
                         ("RFB", 0.3), ("REFK", 0.1), ("REFKL", 0.1), ("REFU", None)]:
            a = P2.simulate(d2, arm, prm, K=4)
            b = P.simulate(d3, arm, prm, K=4)
            for k in ("J", "sends", "receipts"):
                assert np.allclose(a[k], b[k]), (reg, arm, k)


def test_joint_equals_product_when_degenerate():
    d = P.make_data(np.arange(400), 0.08, "R5b4", 0.0)
    for arm in ("REFK", "REFKL"):
        for th in (0.05, 0.3):
            a = P.simulate(d, arm, th, K=4, joint=False, record_sends=True)
            b = P.simulate(d, arm, th, K=4, joint=True, record_sends=True)
            assert np.array_equal(a["send_log"], b["send_log"]), (arm, th)
    # and RF+L4 (F degenerate): joint == product as well
    a = P.simulate(d, "RF", 0.2, K=4, joint=False, obs=("L4",), record_sends=True)
    b = P.simulate(d, "RF", 0.2, K=4, joint=True, obs=("L4",), record_sends=True)
    assert np.array_equal(a["send_log"], b["send_log"])
    # non-degenerate belief: the scores differ somewhere (otherwise the audit is vacuous)
    a = P.simulate(d, "RF", 0.2, K=6, joint=False, record_sends=True)
    b = P.simulate(d, "RF", 0.2, K=6, joint=True, record_sends=True)
    assert not np.array_equal(a["send_log"], b["send_log"])


def _perturb_future(d, donor, t0):
    """Replace channel trace (bad, ok) and L1 noise from slot t0 on with those of other episodes."""
    out = dict(d)
    for k in ("bad_ch", "ok_ch", "u_obs"):
        x = d[k].copy()
        x[..., t0:] = donor[k][..., t0:]
        out[k] = x
    return out


def test_observations_are_causal():
    d = P.make_data(np.arange(300), 0.06, "R5b4", 0.0)
    donor = P.make_data(10 ** 6 + np.arange(300), 0.06, "R5b4", 0.0)
    for t0 in (5, 17, 30):
        dp = _perturb_future(d, donor, t0)
        for obs in P.SETTINGS[:-1]:                       # L0-L3: decisions at slots <= t0 unchanged
            for arm, joint in (("RF", False), ("RFB", True)):
                a = P.simulate(d, arm, 0.1, K=6, joint=joint, obs=obs, record_sends=True)["send_log"]
                b = P.simulate(dp, arm, 0.1, K=6, joint=joint, obs=obs, record_sends=True)["send_log"]
                assert np.array_equal(a[..., :t0 + 1], b[..., :t0 + 1]), (obs, arm, t0)
        # L4 (privileged) uses F_t but nothing later: perturb from t0 + 1
        dp1 = _perturb_future(d, donor, t0 + 1)
        a = P.simulate(d, "RF", 0.1, K=6, obs=("L4",), record_sends=True)["send_log"]
        b = P.simulate(dp1, "RF", 0.1, K=6, obs=("L4",), record_sends=True)["send_log"]
        assert np.array_equal(a[..., :t0 + 1], b[..., :t0 + 1])
    # sanity: L4 does read F_t (perturbing slot t0 changes some decision at t0)
    changed = False
    for t0 in range(3, 30):
        dp = _perturb_future(d, donor, t0)
        a = P.simulate(d, "RF", 0.1, K=6, obs=("L4",), record_sends=True)["send_log"]
        b = P.simulate(dp, "RF", 0.1, K=6, obs=("L4",), record_sends=True)["send_log"]
        changed |= not np.array_equal(a[..., t0], b[..., t0])
    assert changed


def test_r3_settings_vacuous():
    d = P.make_data(np.arange(300), 0.06, "R3", 0.0)
    a = P.simulate(d, "RF", 0.2, K=4, record_sends=True)["send_log"]
    for obs in P.SETTINGS:
        b = P.simulate(d, "RF", 0.2, K=4, obs=obs, record_sends=True)["send_log"]
        assert np.array_equal(a, b), obs


def test_window_model():
    for D in (0, 1, 3):
        S, TW, init, dS = P.window_model("R5b4", D)
        assert S == 2 ** (D + 1)
        assert np.allclose(TW.sum(1), 1) and np.allclose(init.sum(), 1)
        assert np.allclose(init @ TW, init)                # stationary window distribution
        e, TM, pi = P.link_model("R5b4")
        assert np.allclose(np.bincount(np.arange(S) & 1, init), pi)


def test_link_posterior_calibrated_and_l4_exact():
    d = P.make_data(np.arange(2000), 0.06, "R5b4", 0.0)
    for obs in (("L0",), ("L1", 0.2), ("L2", 4), ("L3", 2), ("L3", 4)):
        r = P.simulate(d, "RF", 0.2, K=6, obs=obs, record=True)["rec"]
        pb, tb = r["p_bad"].ravel(), r["true_bad"].ravel()
        for lo, hi in [(0.0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.01)]:
            sel = (pb >= lo) & (pb < hi)
            if sel.sum() > 2000:
                assert abs(pb[sel].mean() - tb[sel].mean()) < 0.03, (obs, lo, pb[sel].mean(), tb[sel].mean())
    r = P.simulate(d, "RF", 0.2, K=6, obs=("L4",), record=True)["rec"]
    assert np.allclose(r["p_bad"], r["true_bad"])


def test_charged_budget():
    d = P.make_data(np.arange(200), 0.1, "R5b4", 0.0)
    assert P.n_reports(("L1", 0.1)) == 78 and P.n_reports(("L2", 4)) == 18 and P.n_reports(("L3", 4)) == 72
    o = P.simulate(d, "RF", 0.02, K=4, obs=("L1", 0.1), kappa=P.KAPPA)        # 4 - 78/16 < 1 -> no sends
    assert o["sends"].max() == 0
    o = P.simulate(d, "RF", 0.02, K=6, obs=("L2", 4), kappa=P.KAPPA)          # 6 - 18/16 = 4.875 -> <= 4 sends
    assert o["sends"].max() <= 4


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted((k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)):
        try:
            fn()
            print("PASS", name, flush=True)
        except Exception as ex:  # noqa: BLE001
            fails += 1
            import traceback
            traceback.print_exc()
            print("FAIL", name, repr(ex), flush=True)
    print(f"{fails} failed")
    sys.exit(1 if fails else 0)
