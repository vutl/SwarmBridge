"""Tests of the A5 scaling-retrain split logic and metric aggregation (a5scale.py, label-scaling.md s8)."""
import json
from pathlib import Path

import numpy as np
import pytest

import a5scale as S

ROOT = Path(__file__).resolve().parents[4]
HAVE = (ROOT / "runs/swarmwm/a5/subsets_full.json").exists() and (ROOT / "runs/swarmwm/uav3d_v1_manifest_full.json").exists()


def test_strat_folds_partition_and_balance():
    cell = {i: f"town0{i % 3}_row{i % 5}" for i in range(200)}
    folds = S.strat_folds(list(cell), cell, 5, 1)
    allf = sorted(x for f in folds for x in f)
    assert allf == sorted(cell)
    sizes = [len(f) for f in folds]
    assert max(sizes) - min(sizes) <= 1
    assert folds == S.strat_folds(list(cell), cell, 5, 1)          # deterministic


@pytest.mark.skipif(not HAVE, reason="manifest / subsets not available")
def test_splits_invariants():
    sub, cell, dec, E = S.scene_sets()
    sp = S.splits()
    for k in ("140", "300", "500"):
        tr, te = sp[f"s{k}"]
        assert te == E and not set(tr) & set(E)
    assert set(dec) <= set(sub["140"])
    ef = [sp[f"e686_f{i}"] for i in range(5)]
    assert sorted(x for _, te in ef for x in te) == E                 # E folds partition E
    for tr, te in ef:
        assert set(sub["500"]) <= set(tr) and not set(tr) & set(te)
    for grp in ("rcv_f", "loro_row", "loto_"):
        tes = [v[1] for k, v in sp.items() if k.startswith(grp)]
        assert sorted(x for t in tes for x in t) == sorted(sub["686"])  # each family covers the pool exactly once


@pytest.mark.skipif(not (ROOT / "runs/swarmwm/a5/scale/evalsets.json").exists(), reason="evalsets not built")
def test_evalsets():
    e = json.load(open(ROOT / "runs/swarmwm/a5/scale/evalsets.json"))
    sel = set(json.load(open(ROOT / "runs/swarmwm/a5/gen_newrows/selection.json"))["scenes"])
    _, _, _, E = S.scene_sets()
    En = {S.sname(x) for x in E}
    assert set(e["C"]) <= En and set(e["C"]) <= sel
    assert set(e["Cplus"]) <= En and not set(e["Cplus"]) & sel and len(e["Cplus"]) == 32
    assert set(e["efold"]) == En


def test_metrics_ratio_and_bootstrap_identity():
    rng = np.random.default_rng(0)
    n = 400
    score, U = rng.normal(size=n), rng.integers(-2, 3, n).astype(float)
    gid = np.repeat(np.arange(100), 4)
    scene = np.repeat(np.arange(10), 40)
    d = S.dec_arrays(score, U, gid, scene, 0.2)
    uniq = np.unique(d["scene"])
    Ssum = S.scene_sums(d, uniq, {0.1: 0.5})
    m = S.metrics_from(Ssum)
    assert np.isclose(m["U_per_dec"], d["chosen"].mean())
    w = np.ones((3, len(uniq)))
    mb = S.metrics_from(Ssum, w)
    assert np.allclose(mb["U_per_dec"], m["U_per_dec"]) and np.allclose(mb["top1"], m["top1"])


def test_rate_thresholds_monotone():
    rng = np.random.default_rng(1)
    s = rng.normal(size=1000)
    gid = np.repeat(np.arange(250), 4)
    th, mb = S.rate_thresholds(s, gid, np.full(1000, 200.0))
    assert all(a >= b for a, b in zip(th, th[1:]))                 # higher rate -> lower threshold
