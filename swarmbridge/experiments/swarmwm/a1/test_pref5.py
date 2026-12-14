"""Tests for pref5 (pre-registration 2026-12-15_cisdm/pref-transition-prereg.md section 8). Smoke seeds only."""
import numpy as np
import pytest

import pref4 as P4
import pref5 as P5

SEEDS = 12_950_000 + np.arange(48)          # smoke range of 0d (never used for results)
ROLLP = dict(base=("LT", (0.5, 10)), M=32)


class ConstRho:
    """rho = h_o through the new code paths (not the Hazard class)."""
    name = "const"

    def rho(self, X):
        return X[:, 8].copy()

    def grid(self, ctx, t0):
        g = np.zeros((ctx.shape[0], 2, P5.T + 2, P5.NMAX + 1))
        g[:] = ctx[:, :, 8][:, :, None, None]
        return g


def data(hz=(0.24, 0.06), reg="R5b4", eps=0.0, seeds=SEEDS):
    return P4.make_data(seeds, hz[0], hz[1], reg, eps)


ARMS = [("nocomm", None), ("REFC", None), ("EoCR", 4), ("RF", 0.3), ("RFB", 0.3), ("REFK", 0.2), ("REFKL", 0.2),
        ("MYO", 0.2), ("LT", (0.5, 10)), ("LTB", (0.5, 10)), ("ROLL1", ROLLP), ("ROLL2", ROLLP)]


@pytest.mark.parametrize("reg,eps", [("R5b4", 0.0), ("R3", 0.0), ("R5b4", 0.2)])
def test_default_path_reproduces_pref4(reg, eps):
    d = data(reg=reg, eps=eps)
    for arm, prm in ARMS:
        if arm == "ROLL2" and reg != "R5b4":
            continue
        a = P4.simulate(d, arm, prm, K=4)
        b = P5.simulate5(d, arm, prm, K=4)
        for k in ("J", "sends", "stale", "receipts"):
            assert np.array_equal(a[k], b[k]), (arm, reg, eps, k)


def test_recording_does_not_change_behaviour():
    d = data()
    for arm, prm in [("RFB", 0.3), ("EoCR", 4), ("ROLL1", ROLLP)]:
        a = P4.simulate(d, arm, prm, K=4)
        b = P5.simulate5(d, arm, prm, K=4, record_w=True, eval_models=[P5.Hazard()])
        assert np.array_equal(a["J"], b["J"])
        X = b["wrec"]["X"]
        assert X.shape == (P5.T - 1, len(SEEDS), 3, 2, len(P5.FEAT_W))
        assert b["wrec"]["y"].shape == (P5.T - 1, len(SEEDS), 3, 2)


def test_const_rho_path_close_to_wt_path():
    d = data(hz=(0.12, 0.03))
    for arm, prm in [("RFB", 0.3), ("ROLL1", ROLLP)]:
        a = P5.simulate5(d, arm, prm, K=4)
        b = P5.simulate5(d, arm, prm, K=4, rho_model=ConstRho())
        assert np.mean(a["J"] == b["J"]) >= 0.97, arm
        assert abs(a["J"].mean() - b["J"].mean()) < 2e-3


def test_filter_rho_equals_wt_numerically():
    d = data()
    rng = np.random.default_rng(0)
    f1 = P5.Filter(4, d["V"], "R5b4", d["hz"], 0.0, 7)
    f2 = P5.Filter(4, d["V"], "R5b4", d["hz"], 0.0, 7)
    f1.b = f2.b = rng.random(f1.b.shape)
    f1.b = f1.b / f1.b.sum((3, 4, 5), keepdims=True)
    f2.b = f1.b.copy()
    sp = np.zeros((4, 3, 2), bool)
    cp = np.zeros((4, 3, 2), np.int64)
    f1.predict(sp, cp)
    f2.predict(sp, cp, np.broadcast_to(d["hz"][::-1][None, None, :], (4, 3, 2)).copy())
    assert np.allclose(f1.b, f2.b, atol=1e-14)


def _perturb_after(d, t0, seed=1):
    g = np.random.default_rng(seed)
    e = dict(d)
    for k in ("ok_ch", "bad_ch"):
        x = d[k].copy()
        x[..., t0 + 1:] = g.random(x[..., t0 + 1:].shape) < 0.5
        e[k] = x
    x = d["sw"].copy()                      # future switches removed (versions must stay within gv)
    x[..., t0 + 1:] = False
    e["sw"] = x
    nu = d["nu"].copy()
    nu[..., t0 + 1:] = g.random(nu[..., t0 + 1:].shape)
    e["nu"] = nu
    return e


class TinyM1(P5.M1):
    pass


def _toy_m1():
    g = np.random.default_rng(3)
    X = np.zeros((4000, len(P5.FEAT_W)))
    X[:, 0] = g.integers(1, 40, 4000)
    X[:, 1] = g.integers(0, 4, 4000)
    X[:, 6], X[:, 7], X[:, 8], X[:, 9], X[:, 10], X[:, 11], X[:, 12] = 4, 0.24, 0.06, 0.7, 1, np.log2(5), 0
    y = g.random(4000) < 0.03
    return P5.M1().fit(X, y)


@pytest.mark.parametrize("kw", [dict(), dict(wmode="true"), dict(wmode="priv"), dict(imag="obs"),
                                dict(rho_model="m1"), dict(rho_model="m1", imag="obs")])
def test_causality(kw):
    kw = dict(kw)
    if kw.get("rho_model") == "m1":
        kw["rho_model"] = _toy_m1()
    d = data(seeds=SEEDS[:24])
    t0 = 15
    a = P5.simulate5(d, "ROLL1", ROLLP, K=4, record=True, **kw)
    b = P5.simulate5(_perturb_after(d, t0), "ROLL1", ROLLP, K=4, record=True, **kw)
    assert np.array_equal(a["send_log"][..., :t0 + 1], b["send_log"][..., :t0 + 1]), kw


def test_m1_recovers_known_rho():
    g = np.random.default_rng(5)
    n = 200_000
    X = np.zeros((n, len(P5.FEAT_W)))
    X[:, 0] = g.integers(1, 40, n)
    X[:, 1] = g.integers(0, 3, n)
    X[:, 6], X[:, 7], X[:, 8], X[:, 9], X[:, 10], X[:, 11], X[:, 12] = 4, 0.24, 0.06, 0.7, 1, np.log2(5), 0
    true = 0.02 + 0.03 * X[:, 1] + 0.002 * (X[:, 0] // 5)
    y = g.random(n) < true
    m = P5.M1().fit(X, y)
    assert np.abs(m.rho(X) - true).max() < 0.01
    # unseen regime -> backs off to the regime-free level
    X2 = X[:100].copy()
    X2[:, 11] = np.log2(17)
    assert np.abs(m.rho(X2) - true[:100]).max() < 0.01
    st = m.state()
    m2 = P5.M1.from_state(st)
    assert np.allclose(m2.rho(X[:500]), m.rho(X[:500]))


def test_m1_grid_matches_rho():
    m = _toy_m1()
    ctx = np.zeros((3, 2, len(P5.FEAT_W)))
    ctx[..., 6:] = [4, 0.24, 0.06, 0.7, 1, np.log2(5), 0]
    g = m.grid(ctx, 5)
    X = ctx[0, 0].copy()
    X[0], X[1] = 12, 2
    assert abs(g[1, 0, 12, 2] - m.rho(X[None])[0]) < 1e-12


def test_r3_forward_state_degenerate():
    d = data(reg="R3")
    f = P5.Filter(len(SEEDS), d["V"], "R3", d["hz"], 0.0, 7)
    assert f.b[..., 1, :, :].sum() == 0
    f.predict(np.zeros((len(SEEDS), 3, 2), bool), np.zeros((len(SEEDS), 3, 2), np.int64))
    assert f.b[..., 1, :, :].sum() == 0


def test_greedy_helper_matches_pref():
    g = np.random.default_rng(1)
    p = g.integers(0, 7, (200, 2))
    t = g.integers(0, 7, (200, 2))
    gx, gy = P5._greedy_to(p[:, 0], p[:, 1], t[:, 0], t[:, 1])
    ref = P4.greedy(p, t)
    assert np.array_equal(np.stack([gx, gy], 1), ref)


def test_obs_and_model_arms_run():
    d = data(seeds=SEEDS[:24])
    m = _toy_m1()
    for kw in (dict(imag="obs"), dict(rho_model=m), dict(rho_model=m, imag="obs"), dict(wmode="priv")):
        o = P5.simulate5(d, "ROLL1", ROLLP, K=4, **kw)
        assert np.all((o["J"] >= 0) & (o["J"] <= 1)) and np.all(o["sends"] <= 4)
