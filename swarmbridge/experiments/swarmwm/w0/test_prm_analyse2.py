"""prm_analyse2 worker pool, recovery flag and prm_policy version guard."""
import os
import pickle
import signal

import numpy as np
import pytest

import prm_analyse2 as A2
import prm_policy as PP


def _sq(x):
    return x * x


def _die_once(a):
    flag, x = a
    if x == 2 and not os.path.exists(flag):
        open(flag, "w").close()
        os.kill(os.getpid(), signal.SIGKILL)
    return x + 10


def _bad(x):
    raise ValueError("job failed")


def test_pmap_order_retry_and_errors(monkeypatch, tmp_path):
    monkeypatch.setattr(A2, "JOBS", 2)
    assert A2.pmap(_sq, list(range(7))) == [x * x for x in range(7)]
    jobs = [(str(tmp_path / "died"), x) for x in range(5)]
    assert A2.pmap(_die_once, jobs) == [x + 10 for x in range(5)]        # a killed worker neither hangs nor loses jobs
    with pytest.raises(ValueError):
        A2.pmap(_bad, [1, 2])


def test_recovery_flag(monkeypatch):
    rng = np.random.default_rng(0)
    den = np.full(30, 100.0)
    S = rng.normal(0, 1, (30, len(A2.QS)))
    big, none = S + 5 + rng.normal(0, 1, S.shape), S + rng.normal(0, 5, S.shape)
    for C, ok in ((big, True), (none, False)):
        r, con = A2.curves_report({"S": (S, den), "S+C": (C, den), "S+AB": (S + 1, den), "S+AB+PRMg": (S + 2, den)})
        assert all(r["S+AB"][str(q)]["rec_stable"] for q in A2.QS) is ok
        assert not ok or abs(r["S+AB"]["0.1"]["dS"] - 0.01) < 1e-12
        assert abs(con["S+AB+PRMg - S+AB"]["0.1"][0] - 0.01) < 1e-12


def test_arm_specs_match_deployment_design():
    n = 3
    P = {"S": np.full((n, 2), 1.0), "AB": np.full((n, 3), 2.0), "G": np.full((n, 4), 3.0), "z": np.full((n, 5), 4.0)}
    for arm, rule in (("S+PRMg", "PRMg"), ("S+AB+PRMg", "ABPRMg"), ("S+PRM", "PRM2"), ("S+AB+PRM", "ABPRM2"),
                      ("S+AB+PRMg+PRM", "HYB2")):
        want = np.concatenate([P[k] for k in A2.ARMS[arm].split()], 1)
        assert np.array_equal(PP.design(P["S"], P["AB"], P["G"], P["z"], rule), want), arm


def test_version_guard_and_const(monkeypatch, tmp_path):
    monkeypatch.setattr(PP, "MODELS", tmp_path)
    for v, good, bad in ((2, "HYB2", "PRM"), (1, "PRM", "HYB2")):
        monkeypatch.setattr(PP, "_M", {})
        pickle.dump(dict(cols=[], models={}, version=v), open(tmp_path / "stage_a.pkl", "wb"))
        for r in ("PRMg", good):
            pickle.dump(dict(rule=r, model=r), open(tmp_path / f"{r}.pkl", "wb"))
        assert PP._load("PRMg")[1] == "PRMg" and PP._load(good)[1] == good
        with pytest.raises(ValueError):
            PP._load(bad)                                                # also after another rule was loaded
    c = PP.fit_clf(np.zeros((4, 2)), np.zeros(4, int))
    assert np.allclose(c.predict_proba(np.zeros((3, 2))), [[1, 0]] * 3)
