"""tests of prm_aplab: python -I test_prm_aplab.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prm_aplab as A  # noqa: E402


def nap(score, tp):
    """N x AP without the envelope."""
    o = np.argsort(-score, kind="stable")
    t = tp[o].astype(float)
    return float((t * np.cumsum(t) / np.arange(1, len(t) + 1)).sum())


def main():
    g = np.random.default_rng(0)
    n = 40000
    s = g.normal(size=n) * 2
    y = g.random(n) < 1 / (1 + np.exp(-s))
    ref = A.table(s, y)
    # 1. one added estimate: exact finite difference against the influence functions
    for x in (3.0, 1.0, 0.0, -1.5, -4.0):
        for t in (True, False):
            d = nap(np.r_[s, x], np.r_[y, t]) - nap(s, y)
            h = np.interp(x, ref["s"], ref["h1" if t else "h0"])
            assert abs(d - h) < 5e-3 * max(1, abs(d)), (x, t, d, h)
    # 2. a batch of removals, additions and score changes: additive value close to the true change
    idx = g.permutation(n)[:150]
    s2, y2 = s.copy(), y.copy()
    s2[idx] += 0.5
    add_s, add_y = g.normal(size=120), g.random(120) < 0.7
    true = nap(np.r_[s2, add_s], np.r_[y2, add_y]) - nap(s, y)
    ev = lambda a, b: np.c_[a, np.where(b, 0, -1)]  # noqa: E731
    lin = A.value(ev(np.r_[s2[idx], add_s], np.r_[y2[idx], add_y]), ref) - A.value(ev(s[idx], y[idx]), ref)
    assert abs(lin - true) < 0.05 * abs(true), (lin, true)
    # 3. signs, limits, empty frame
    assert (ref["h1"] > 0).all() and (ref["h0"] <= 0).all() and (np.diff(ref["h0"]) <= 1e-12).all()
    assert A.value(np.zeros((0, 5)), ref) == 0.0
    # 4. several references in one pass: equal to one np.interp sum per reference, scores outside the knots included, empty group kept
    h = g.random(n) < 0.3
    refs = [ref, A.table(s[h], y[h]), A.table(s[~h] + 0.4, y[~h])]
    q, t, k = np.r_[g.normal(size=500) * 3, -50.0, 50.0], g.random(502) < 0.4, g.integers(0, 40, 502)
    k[k == 7] = 8
    V = A.values(q, t, k, 40, *A.merge(refs))
    for j, r in enumerate(refs):
        want = [A.value(ev(q[k == i], t[k == i]), r) for i in range(40)]
        assert np.allclose(V[:, j], want, atol=1e-9), j
    assert (V[7] == 0).all() and (A.values(q[:0], t[:0], k[:0], 3, *A.merge(refs)) == 0).all()
    print("4 checks passed")


if __name__ == "__main__":
    main()
