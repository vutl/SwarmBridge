"""Checks of the lock statistics (lock_stats.py) against a direct computation. pytest."""
import collections

import numpy as np

import lock_stats as L
from coverage2 import pr_summary
from plan2_analyse import interp


def fake(rng, ns=9, shift=0.0, thr=(1, 2, 3)):
    per = {}
    for s in range(ns):
        g = 40 + 3 * s
        per[f"s{s}"] = {}
        for t in thr:
            n = int(rng.integers(60, 120))
            y = (rng.random(n) < .35 + .05 * t + shift).astype(float)
            per[f"s{s}"][t] = (np.c_[rng.normal(y, 1.0), y, np.ones(n), np.zeros(n)], {1: g}, 100.0 * t * (1 + .1 * s), 10.0)
    return per


def arms_of(per, fam):
    names, out = sorted(per), {}
    for t in per[names[0]]:
        rec = [per[s][t][0] for s in names]
        sc, tp = np.concatenate([r[:, 0] for r in rec]), np.concatenate([r[:, 1] for r in rec])
        si = np.repeat(np.arange(len(names)), [len(r) for r in rec])
        o = np.argsort(-sc, kind="stable")
        out[f"{fam}-T{t}"] = (tp[o].astype(np.int32), si[o].astype(np.int32), *(np.array([v(per[s][t]) for s in names], float)
                              for v in (lambda x: sum(x[1].values()), lambda x: x[2], lambda x: x[3])))
    return names, out


def test_weighted_ap_equals_ap_of_repeated_scenes():
    rng = np.random.default_rng(1)
    per = fake(rng)
    names, arms = arms_of(per, "x")
    for b in range(20):
        idx = rng.integers(0, len(names), len(names))
        n = collections.Counter()
        for i in idx:
            n.update(per[names[i]][2][1])
        want = pr_summary(np.concatenate([per[names[i]][2][0] for i in idx]), n, .5)["AP"]
        tp, si, g, *_ = arms["x-T2"]
        assert abs(L.ap_weighted(tp, si, np.bincount(idx, minlength=len(names)), g) - want) < 1e-12


def test_rate_is_reinterpolated_in_every_replicate():
    rng = np.random.default_rng(2)
    per = fake(rng)
    names, arms = arms_of(per, "x")
    v = {}
    L._G.update(arms=arms, W=np.stack([np.bincount(rng.integers(0, 9, 9), minlength=9) for _ in range(30)]).astype(np.int32))
    for a in arms:
        v[a] = L.arm_job(a)[1]
    V = np.stack([v[a] for a in sorted(arms)])
    z = L.curve_at(V, .022)
    for i in range(31):
        assert abs(z[i] - interp(V[:, i, 0], V[:, i, 1], .022)) < 1e-12
    assert np.ptp(V[1, 1:, 0]) > 0                                   # rates differ between replicates
    assert np.isnan(L.curve_at(V, .2)).all() and np.isnan(interp(V[:, 0, 0], V[:, 0, 1], .2))


def test_sequence_stops_and_fallback_rate():
    rng = np.random.default_rng(3)
    A = {}
    for f, sh in (("a", .15), ("b", 0.0), ("c", .15), ("d", 0.0)):
        names, x = arms_of(fake(np.random.default_rng(7 if f != "c" else 7), shift=sh), f)
        A.update(x)
    fam = {k: k for k in "abcd"}
    r = L.analyse(names, A, fam, [("a", "b"), ("a", "c"), ("a", "d")], [], [("a", "c")], [.0005], [.022, .05], 200, 1, choose=[("best", ["b", "a"])])
    s = r["sequence"]
    assert s[0]["passed"] and s[0]["confirmatory"] and not s[1]["passed"] and s[2]["passed"] and not s[2]["confirmatory"]
    assert r["common_rate"] == .022 and r["chosen"]["best"]["rule"] == "a" and r["tost"]["a - c"]["0.022"]["inside"]["0.0005"]
    r = L.analyse(names, A, fam, [("a", "b")], [], [], [.0005], [.9, .022], 50, 1)
    assert r["common_rate"] == .022 and not r["levels"]["a"]["0.9"]["supported"]
    r = L.analyse(names, A, fam, [("a", "b")], [], [], [.0005], [.9], 50, 1)
    assert r["common_rate"] is None and r["sequence"][0]["rate"] is None and not r["sequence"][0]["confirmatory"]


def test_kernel_equals_numpy():
    f = L.kernel()
    if f is None:
        import pytest
        pytest.skip("no C compiler")
    rng = np.random.default_rng(3)
    for n, S in ((1, 1), (50, 3), (5000, 12), (20000, 40)):
        tp, si = (rng.random(n) < 0.4).astype(np.int32), rng.integers(0, S, n).astype(np.int32)
        n_gt = rng.integers(1, 50, S).astype(float)
        buf = (np.empty(n), np.empty(n, np.int32))
        for _ in range(20):
            w = np.bincount(rng.integers(0, S, S), minlength=S).astype(np.int32)            # scenes with weight 0 included
            assert abs(L.ap_fast(tp, si, w, n_gt, f, buf) - L.ap_weighted(tp, si, w, n_gt)) < 1e-12
