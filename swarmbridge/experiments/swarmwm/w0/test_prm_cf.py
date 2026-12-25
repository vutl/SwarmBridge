"""Counterfactual PRM targets (prm_cf.py): minimal synthetic scenes through the real channel, arrival, fusion and
evaluation code. Object 1 stands still at (50, 50); r = 0 never detects anything unless own is given."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

import a5data as AD
import chan as CHM
import planning3 as P3
import prm_cf as PC
import prm_data as PD

OBJ = np.array([50.0, 50.0])
F0 = 5
VAR = np.array([0.2, 0.2])


@pytest.fixture(autouse=True)
def _validity(monkeypatch):
    monkeypatch.setattr(P3, "validity", lambda *a, **k: 0.9)


def _rx(monkeypatch, msgs, own=None, reg="R0", seed=0):
    """msgs {(sender, tid): fn(f) -> position}; own: list of (pos, var, u) of the receiver, every frame."""
    monkeypatch.setattr(P3, "own_set", lambda *a: [] if own is None else [tuple(e) for e in own])
    T = np.arange(AD.NF) * 0.5
    scene = SimpleNamespace(T=T, objt_msg=lambda s, tid, f: (np.asarray(msgs[(s, tid)](f), float), np.zeros(2), VAR),
                            labels=[[[] for _ in range(AD.NF)] for _ in range(5)])
    gt = [(np.array([1]), OBJ[None].copy()) for _ in range(AD.NF)]
    groups = {(r, f): np.array([1]) for r in range(5) for f in range(AD.NF)}
    return PC.Rx(scene, gt, set(), groups, 0, seed, CHM.regime(reg))


def _run(rx, act, keys, f=F0, s_op=0.0):
    gpos = [{1: OBJ} for _ in range(AD.NF)]
    snaps, fact = PC.snapshots(rx.step, act, AD.NF, ({}, [], []))
    Y, dl = PC.decision_targets(rx, snaps[f], act, rx.views(fact, 0), f, keys, [1] * len(keys), gpos, s_op)
    return {t: Y[:, :, j] for j, t in enumerate(PC.TARGETS)}, dl


def _arrived(d):
    return [j for j, k in enumerate(PC.K) if k >= d]


def _seed_with(reg, f, s, pred):
    return next(x for x in range(2000) if pred(CHM.packet(CHM.regime(reg), x, f, s, 0)))


def test_executed_candidate_reviewer_case(monkeypatch):
    """no self-observation, nothing held, the behaviour sends the evaluated candidate at f, delivered, no duplicate."""
    c = (1, 7)
    rx = _rx(monkeypatch, {c: lambda f: OBJ})
    y, (d,) = _run(rx, {F0: c}, [c])
    a = _arrived(d)
    assert a and d >= 0
    for t in ("held0", "cov0", "fcov0", "mcov0"):
        assert (y[t][0] == 0).all(), t
    for t in ("held1", "cov1", "fcov1", "mcov1", "fgp", "pgp", "mgp"):
        assert (y[t][0, a] == 1).all() and (np.delete(y[t][0], a) == 0).all(), t
    assert (y["fgn"] == 0).all() and (y["pgn"] == 0).all() and (y["mgn"] == 0).all()
    # version-1 definition: SKIP coverage contains the executed message, gain vanishes (the reported bug)
    assert (y["covL"][0, a] == 1).all() and (y["gainL"][0] == 0).all() and (y["send"][0, a] == 1).all()


def test_different_executed_candidate(monkeypatch):
    """another sender's copy of the same object was executed at f: it must not leak into SKIP or into SEND(c)."""
    c, e = (1, 7), (2, 9)
    rx = _rx(monkeypatch, {c: lambda f: OBJ, e: lambda f: OBJ + [0.5, 0]})
    y, (d,) = _run(rx, {F0: e}, [c])
    assert (y["cov0"][0] == 0).all() and (y["fgp"][0, _arrived(d)] == 1).all()
    de = CHM.packet(CHM.regime("R0"), 0, F0, 2, 0)[1] - F0
    assert (y["covL"][0, _arrived(de)] == 1).all()                     # version 1 credited the other message to SKIP


def test_later_duplicate_is_kept_in_both_branches(monkeypatch):
    c = (1, 7)
    rx = _rx(monkeypatch, {c: lambda f: OBJ})
    act = {F0: c, F0 + 2: c}
    y, (d,) = _run(rx, act, [c])
    d2 = CHM.packet(CHM.regime("R0"), 0, F0 + 2, 1, 0)[1] - F0
    for j, k in enumerate(PC.K):
        assert y["cov0"][0, j] == float(k >= d2) and y["cov1"][0, j] == float(k >= min(d, d2))
        assert y["fgp"][0, j] == float(min(d, d2) <= k < d2)


def test_previously_held_copy_gives_no_gain(monkeypatch):
    c = (1, 7)
    rx = _rx(monkeypatch, {c: lambda f: OBJ})
    y, _ = _run(rx, {F0 - 4: c, F0: c}, [c])
    assert (y["cov0"][0] == 1).all() and (y["cov1"][0] == 1).all() and (y["fgp"][0] == 0).all()


def test_packet_replacement_gives_loss(monkeypatch):
    """a good copy is held; the newer message of the same track is 5 m off and replaces it: G- = 1, G+ = 0."""
    c = (1, 7)
    rx = _rx(monkeypatch, {c: lambda f: OBJ if f < F0 else OBJ + [5.0, 0]})
    y, (d,) = _run(rx, {F0 - 4: c}, [c])
    a = _arrived(d)
    assert (y["cov0"][0] == 1).all() and (y["fcov0"][0] == 1).all()
    for t in ("fgn", "pgn", "mgn"):
        assert (y[t][0, a] == 1).all() and (np.delete(y[t][0], a) == 0).all(), t
    assert (y["fgp"] == 0).all()


def test_fusion_differs_from_proxy(monkeypatch):
    """own estimate 1.8 m off covers the object; a confident copy 3.6 m off is associated and pulls the fused estimate
    beyond 2 m: the own-or-held proxy says covered, the fused output is a coverage loss."""
    c = (1, 7)
    own = [(OBJ + [1.8, 0], np.array([4.0, 4.0]), 0.9)]
    rx = _rx(monkeypatch, {c: lambda f: OBJ + [3.6, 0]}, own=own)
    y, (d,) = _run(rx, {}, [c])
    j = _arrived(d)[0]
    assert y["own"][0, j] == 1 and y["cov1"][0, j] == 1 and y["pgn"][0, j] == 0
    assert y["fcov0"][0, j] == 1 and y["fcov1"][0, j] == 0 and y["fgn"][0, j] == 1


@pytest.mark.parametrize("reg", ["R0", "Li30", "Lb30", "D4"])
def test_channel_same_in_both_branches(monkeypatch, reg):
    """lost: SEND(c) equals SKIP; delayed: the gain starts at the regime's arrival frame. History and later messages
    use the same regime."""
    c, h = (1, 7), (2, 9)
    R = CHM.regime(reg)
    dmax = R.dmax
    seed = _seed_with(reg, F0, 1, lambda p: not p[0] and p[1] - F0 == dmax)
    rx = _rx(monkeypatch, {c: lambda f: OBJ, h: lambda f: OBJ}, reg=reg, seed=seed)
    y, (d,) = _run(rx, {F0: c}, [c])
    assert d == dmax
    assert [int(v) for v in y["fgp"][0]] == [int(k >= dmax) for k in PC.K]
    if R.loss:
        seed = _seed_with(reg, F0, 1, lambda p: p[0])
        rx = _rx(monkeypatch, {c: lambda f: OBJ, h: lambda f: OBJ}, reg=reg, seed=seed)
        y, (d,) = _run(rx, {F0: c}, [c])
        assert d == -1 and (y["cov1"] == 0).all() and (y["fgp"] == 0).all()
        seed = _seed_with(reg, F0 - 4, 2, lambda p: p[0])               # a lost HISTORY packet is not held
        rx = _rx(monkeypatch, {c: lambda f: OBJ, h: lambda f: OBJ}, reg=reg, seed=seed)
        y, _ = _run(rx, {F0 - 4: h}, [c])
        assert (y["cov0"] == 0).all()


def test_mismatch_with_reference_raises(monkeypatch):
    c = (1, 7)
    rx = _rx(monkeypatch, {c: lambda f: OBJ})
    act = {}
    snaps, fact = PC.snapshots(rx.step, act, AD.NF, ({}, [], []))
    good = [[v[2] for v in rx.views(PC.rollout(rx.step, snaps[F0], act, F0, a, 6, AD.NF), F0)] for a in (None, c)]
    gpos = [{1: OBJ} for _ in range(AD.NF)]
    args = (rx, snaps[F0], act, rx.views(fact, 0), F0, [c], [1], gpos, 0.0)
    PC.decision_targets(*args, ref_evals=good)
    with pytest.raises(AssertionError):
        PC.decision_targets(*args, ref_evals=[good[1], good[1]])


def test_rows_nan_for_false_tracks(monkeypatch):
    c = (1, 7)
    rx = _rx(monkeypatch, {c: lambda f: OBJ})
    snaps, fact = PC.snapshots(rx.step, {}, AD.NF, ({}, [], []))
    gpos = [{1: OBJ} for _ in range(AD.NF)]
    Y, _ = PC.decision_targets(rx, snaps[F0], {}, rx.views(fact, 0), F0, [c], [-1], gpos, 0.0)
    assert np.isnan(Y).all()
    Y, _ = PC.decision_targets(rx, snaps[AD.NF - 2], {}, rx.views(fact, 0), AD.NF - 2, [c], [1], gpos, 0.0)
    assert not np.isnan(Y[0, :2]).any() and np.isnan(Y[0, 2:]).all()
