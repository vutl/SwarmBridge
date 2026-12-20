"""Equivalence of a5fast.pair5_scene with a5data.pair5_scene.

1. Unit tests of the convergence rule (always run).
2. Scene-level equivalence: compares the pickles written by a5prof.py for impl 'orig' and 'fast' on the same scenes
   (runs/swarmwm/scripts/a5_prof.sh ... orig / fast). Set A5_EQ_DIR to that output directory; skipped otherwise.
   Every field must match: base, base_gospa, n_gt, and per decision keys, flags, executed, bits, X, evals, traces,
   gids (floats bit-identical up to NaN placement; the fast path does the same arithmetic in the same order).
"""
import gzip
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _a5fast():
    os.environ.setdefault("PLAN_VALID", str(Path(__file__).resolve().parents[4] / "runs/swarmwm/planning3/validity.json"))
    import a5fast
    return a5fast


def e(ts, x=0.0):
    return (np.array([x, 0.0]), np.array([1.0, 0.0]), np.array([0.5, 0.5]), ts, None)


def test_converged_rules():
    F = _a5fast()
    p1 = [(5, 3, (0, 1, np.zeros(2), np.zeros(2), np.ones(2), 1.0))]
    # identical
    assert F.converged({(0, 1): e(1.0)}, list(p1), {(0, 1): e(1.0)}, list(p1), 2.0)
    # equal values but different objects
    assert F.converged({(2, 3): e(1.5, 2.0)}, [], {(2, 3): e(1.5, 2.0)}, [], 2.0)
    # extra entry on the candidate side, fresh or expired: not equivalent (key order of later arrivals differs)
    assert not F.converged({(0, 1): e(1.0), (2, 3): e(1.5)}, [], {(0, 1): e(1.0)}, [], 2.0)
    assert not F.converged({(0, 1): e(1.0), (2, 3): e(1.5)}, [], {(0, 1): e(1.0)}, [], 1.5 + F.C2.MEM_S + 0.01)
    # same key, different entries (fresh or both expired)
    assert not F.converged({(2, 3): e(1.5)}, [], {(2, 3): e(0.5)}, [], 4.0)
    assert not F.converged({(2, 3): e(1.5)}, [], {(2, 3): e(0.5)}, [], 1.5 + F.C2.MEM_S + 0.01)
    # same entries, different key order (fuse follows the table order)
    a = {(0, 1): e(1.0), (2, 3): e(1.5)}
    b = {(2, 3): e(1.5), (0, 1): e(1.0)}
    assert not F.converged(a, [], b, [], 2.0)
    # pending differs
    p2 = [(6, 3, p1[0][2])]
    assert not F.converged({}, p1, {}, p2, 2.0)


def test_min_d2_bit_identical():
    F = _a5fast()
    rng = np.random.default_rng(0)
    for trial in range(3000):
        n, d = int(rng.integers(1, 40)), int(rng.choice([2, 3, 4]))
        base = [(rng.normal(0, 30, d), rng.gamma(1.0, 2.0, d)) for _ in range(n)]
        if trial % 3 == 0 and n > 1:                 # exact and near ties
            base[1] = (base[0][0].copy(), base[0][1].copy())
            base[-1] = (np.nextafter(base[0][0], np.inf), base[0][1].copy())
        if trial % 50 == 7:                          # NaN rows
            base[int(rng.integers(0, n))] = (np.full(d, np.nan), np.ones(d))
        p, var = rng.normal(0, 30, d), rng.gamma(1.0, 2.0, d)
        ref = min(float(((p - x[0]) ** 2 / (var + x[1] + 1e-6)).sum()) for x in base)
        got = F.min_d2(p, var, base, np.array([x[0] for x in base]), np.array([x[1] for x in base]))
        assert (np.isnan(ref) and np.isnan(got)) or ref == got, (trial, ref, got)


def test_subsets_nested_stratified():
    import a5subsets as S
    out = S.subsets()
    assert [len(out[k]) for k in S.SIZES] == list(S.SIZES)
    for a, b in zip(S.SIZES, S.SIZES[1:]):
        assert set(out[a]) <= set(out[b])
    allowed = {i for i in range(1000) if S.split(i) == "train" and i not in S.MINI}
    assert set(out[S.SIZES[-1]]) == allowed
    assert set(out[140]) == {i for i in allowed if S.town_row(i)[1] == 1}
    for size in S.SIZES[1:-1]:                       # new scenes spread evenly over the 16 new cells (cap-aware)
        cnt = {}
        for i in out[size]:
            if S.town_row(i)[1] > 1:
                cnt[S.town_row(i)] = cnt.get(S.town_row(i), 0) + 1
        cells = S.train_cells()
        full = [c for c in cnt if cnt[c] < len(cells[c])]
        assert max(cnt[c] for c in full) - min(cnt[c] for c in full) <= 1
    assert out == S.subsets()                        # deterministic
    for n in range(0, 546):                         # caps sum to 546 (rows 2-5 after the mini exclusion)
        t1, t2 = S.water_fill(n, [35] * 10 + [21] + [35] * 5), S.water_fill(n + 1, [35] * 10 + [21] + [35] * 5)
        assert all(x <= y for x, y in zip(t1, t2)) and sum(t2) == n + 1


def _eq(a, b, path):
    if isinstance(a, dict):
        assert set(a) == set(b), path
        for k in a:
            _eq(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _eq(x, y, f"{path}[{i}]")
    elif isinstance(a, np.ndarray):
        assert a.shape == b.shape, path
        assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), path
    elif isinstance(a, float) and np.isnan(a):
        assert isinstance(b, float) and np.isnan(b), path
    else:
        assert a == b, (path, a, b)


def compare(orig_path, fast_path):
    A = pickle.load(gzip.open(orig_path, "rb"))
    B = pickle.load(gzip.open(fast_path, "rb"))
    for k in ("base", "n_gt", "base_gospa"):
        _eq(A[k], B[k], k)
    assert len(A["decisions"]) == len(B["decisions"])
    n = 0
    for i, (da, db) in enumerate(zip(A["decisions"], B["decisions"])):
        assert set(da) == set(db), i
        for k in sorted(set(da) - {"wall"}):             # every field except the timing
            _eq(da[k], db[k], f"decision{i}/{k}")
        n += len(da["keys"])
    return len(A["decisions"]), n


EQ = os.environ.get("A5_EQ_DIR")


@pytest.mark.skipif(not EQ, reason="set A5_EQ_DIR to an a5prof output dir with orig and fast pickles")
def test_scene_equivalence():
    d = Path(EQ)
    pairs = []
    for fo in sorted(d.glob("pair5_orig_*.pkl.gz")):
        ff = d / fo.name.replace("pair5_orig_", "pair5_fast_")
        if ff.exists():
            pairs.append((fo, ff))
    assert pairs, f"no orig/fast pairs in {d}"
    for fo, ff in pairs:
        nd, nc = compare(fo, ff)
        print(f"EQUIVALENT {fo.name}: {nd} decisions, {nc} candidates")


if __name__ == "__main__":
    d = Path(sys.argv[1])
    for fo in sorted(d.glob("pair5_orig_*.pkl.gz")):
        ff = d / fo.name.replace("pair5_orig_", "pair5_fast_")
        if ff.exists():
            print("EQUIVALENT", fo.name, compare(fo, ff))
