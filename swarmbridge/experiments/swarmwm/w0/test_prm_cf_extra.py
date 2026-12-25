"""Additional edge-case tests for prm_cf.py (26/12 review of the version-2 counterfactual targets).
Covers: no state aliasing between rollouts, snapshots before the action, kept later actions, memory expiry,
bad-id index mapping (evaluation GT index), greedy-matching theft (fused covers, matched does not), s_op threshold,
object absent later, obs flag, meta / executed columns of scene_rows, lossy-path loader (grouping by (r, f), keys, dU)
and check_dU (positive and negative)."""
import collections
import copy
import gzip
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

import a5data as AD
import chan as CHM
import chan_labels as CL
import coverage2 as C2
import planning3 as P3
import prm_cf as PC
import prm_data as PD

OBJ = np.array([50.0, 50.0])
F0 = 5
VAR = np.array([0.2, 0.2])


@pytest.fixture(autouse=True)
def _validity(monkeypatch):
    monkeypatch.setattr(P3, "validity", lambda *a, **k: 0.9)


def _rx(monkeypatch, msgs, own=None, reg="R0", seed=0, gt_objs=None, bad=(), dt=0.5, labels=None, r=0):
    """msgs {(sender, tid): fn(f) -> position}; gt_objs [(gid, position)] (default: object 1 at OBJ)."""
    monkeypatch.setattr(P3, "own_set", lambda *a: [] if own is None else [tuple(e) for e in own])
    T = np.arange(AD.NF) * dt
    scene = SimpleNamespace(T=T, objt_msg=lambda s, tid, f: (np.asarray(msgs[(s, tid)](f), float), np.zeros(2), VAR),
                            labels=labels or [[[] for _ in range(AD.NF)] for _ in range(5)],
                            live=lambda s, f: collections.defaultdict(lambda: {"gt": 1}))
    objs = gt_objs or [(1, OBJ)]
    gt = [(np.array([g for g, _ in objs]), np.array([p for _, p in objs], float)) for _ in range(AD.NF)]
    nkeep = len([1 for g, _ in objs if g not in bad])
    groups = {(rr, f): np.ones(nkeep, int) for rr in range(5) for f in range(AD.NF)}
    return PC.Rx(scene, gt, set(bad), groups, r, seed, CHM.regime(reg))


def _run(rx, act, keys, gids=None, f=F0, s_op=-100.0, gpos=None):
    gpos = gpos or [{1: OBJ} for _ in range(AD.NF)]
    snaps, fact = PC.snapshots(rx.step, act, AD.NF, ({}, [], []))
    Y, dl = PC.decision_targets(rx, snaps[f], act, rx.views(fact, 0), f, keys, gids or [1] * len(keys), gpos, s_op)
    return {t: Y[:, :, j] for j, t in enumerate(PC.TARGETS)}, dl


def _same(a, b):
    """deep equality of states made of dict / list / tuple / ndarray / scalars."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


# ----------------------------------------------------------------------------- (1) aliasing / snapshots / kept actions
def test_no_state_mutation_across_rollouts(monkeypatch):
    c, e = (1, 7), (2, 9)
    rx = _rx(monkeypatch, {c: lambda f: OBJ, e: lambda f: OBJ + [0.5, 0]})
    act = {F0 - 3: e, F0: e, F0 + 2: c}
    snaps, fact = PC.snapshots(rx.step, act, AD.NF, ({}, [], []))
    snaps0, act0 = copy.deepcopy(snaps), copy.deepcopy(act)
    factv = rx.views(fact, 0)
    fact0 = copy.deepcopy(factv)
    pk0 = copy.deepcopy(rx.sim._pk)
    for f in (F0 - 3, F0, F0 + 2):                                      # incl. frames where the logged action is a candidate
        PC.decision_targets(rx, snaps[f], act, factv, f, [c, e], [1, 1], [{1: OBJ} for _ in range(AD.NF)], -100.0)
    assert _same(snaps, snaps0) and _same(act, act0) and _same(factv, fact0)
    assert all(_same(rx.sim._pk[k], pk0[k]) for k in pk0)               # packet cache entries unchanged
    # a second identical call returns the identical targets (no hidden state)
    a, _ = PC.decision_targets(rx, snaps[F0], act, factv, F0, [c, e], [1, 1], [{1: OBJ} for _ in range(AD.NF)], -100.0)
    b, _ = PC.decision_targets(rx, snaps[F0], act, factv, F0, [c, e], [1, 1], [{1: OBJ} for _ in range(AD.NF)], -100.0)
    assert np.array_equal(a, b, equal_nan=True)


def test_snapshot_is_before_the_action(monkeypatch):
    c = (1, 7)
    rx = _rx(monkeypatch, {c: lambda f: OBJ})
    snaps, fact = PC.snapshots(rx.step, {F0: c}, AD.NF, ({}, [], []))
    assert len(snaps) == AD.NF and len(fact) == AD.NF
    assert snaps[F0][2] == [] and snaps[F0][1] == [] and snaps[F0][0] == {}      # nothing sent yet
    assert len(snaps[F0 + 1][2]) == 1                                             # logged at the end of frame F0
    assert snaps[0] == ({}, [], [])


def test_rollout_truncated_at_scene_end_and_length(monkeypatch):
    c = (1, 7)
    rx = _rx(monkeypatch, {c: lambda f: OBJ})
    snaps, _ = PC.snapshots(rx.step, {}, AD.NF, ({}, [], []))
    assert len(PC.rollout(rx.step, snaps[F0], {}, F0, c, 6, AD.NF)) == 7
    assert len(PC.rollout(rx.step, snaps[AD.NF - 3], {}, AD.NF - 3, c, 6, AD.NF)) == 3


def test_later_other_message_kept_in_both_branches(monkeypatch):
    """a later logged message e (other sender, same object) arrives under SKIP and SEND(c) alike; at f + 1 the
    SKIP coverage comes from e only, SEND(c) from c (delay permitting): the gain ends when e arrives."""
    c, e = (1, 7), (2, 9)
    rx = _rx(monkeypatch, {c: lambda f: OBJ, e: lambda f: OBJ})
    act = {F0 + 1: e}
    y, (dc,) = _run(rx, act, [c])
    de = CHM.packet(CHM.regime("R0"), 0, F0 + 1, 2, 0)[1] - F0
    for j, k in enumerate(PC.K):
        assert y["cov0"][0, j] == float(k >= de)
        assert y["cov1"][0, j] == float(k >= min(dc, de))
        assert y["fgp"][0, j] == float(min(dc, de) <= k < de)


def test_skip_equals_factual_when_nothing_logged_at_f(monkeypatch):
    c = (1, 7)
    rx = _rx(monkeypatch, {c: lambda f: OBJ})
    y, _ = _run(rx, {F0 - 4: c}, [c])
    for a, b in (("held0", "heldL"), ("cov0", "covL")):
        assert np.array_equal(y[a], y[b], equal_nan=True), (a, b)


# ----------------------------------------------------------------------------- (3) coverage definitions
def test_memory_expiry_limits_every_coverage(monkeypatch):
    """frame spacing so large that the copy is older than MEM_S at some horizons: send, cov and fused coverage stop."""
    c = (1, 7)
    dt = 2.0
    rx = _rx(monkeypatch, {c: lambda f: OBJ}, dt=dt)
    y, (d,) = _run(rx, {}, [c])
    exp = [float(k >= d and k * dt <= C2.MEM_S) for k in PC.K]
    assert exp != [float(k >= d) for k in PC.K]                          # the test is informative
    for t in ("cov1", "fcov1", "mcov1", "send", "held1"):
        assert [float(v) for v in y[t][0]] == exp, t


def test_matched_vs_fused_greedy_theft(monkeypatch):
    """two objects 1 m apart, one estimate nearer to B: fused coverage of A is 1 (within 2 m), matched coverage of A is 0
    (greedy matching gives the estimate to B); the matched event of B is 1."""
    c = (1, 7)
    A, B = (1, OBJ), (2, OBJ + [1.0, 0.0])
    rx = _rx(monkeypatch, {c: lambda f: OBJ + [0.6, 0.0]}, gt_objs=[A, B])
    gpos = [{1: A[1], 2: B[1]} for _ in range(AD.NF)]
    y, (d, _d2) = _run(rx, {}, [c, c], gids=[1, 2], gpos=gpos)
    j = PC.K.index(2) if d <= 2 else PC.K.index(6)
    assert y["fcov1"][0, j] == 1 and y["mcov1"][0, j] == 0 and y["mgp"][0, j] == 0 and y["fgp"][0, j] == 1
    assert y["fcov1"][1, j] == 1 and y["mcov1"][1, j] == 1 and y["mgp"][1, j] == 1


def test_matched_threshold_s_op(monkeypatch):
    c = (1, 7)
    rx = _rx(monkeypatch, {c: lambda f: OBJ})
    y, (d,) = _run(rx, {}, [c], s_op=-100.0)
    assert y["mgp"][0, -1] == 1
    y, _ = _run(rx, {}, [c], s_op=1e6)                                    # score below the operating point
    assert (y["mcov1"] == 0).all() and (y["mgp"] == 0).all() and (y["fgp"][0, -1] == 1)


def test_bad_id_shifts_evaluation_index(monkeypatch):
    """GT ids [5, 1]; id 5 is a bad (excluded) instance at raw index 0. The evaluation GT contains only id 1 at index
    0, so the matched coverage must use the shifted index; the bad id itself yields NaN targets."""
    c = (1, 7)
    far = OBJ + [100.0, 0.0]
    rx = _rx(monkeypatch, {c: lambda f: OBJ}, gt_objs=[(5, far), (1, OBJ)], bad={5})
    assert rx.gidx[F0] == {1: 0}
    gpos = [{1: OBJ} for _ in range(AD.NF)]                              # bad ids are excluded from gpos
    y, (d,) = _run(rx, {}, [c], gpos=gpos)
    assert y["mcov1"][0, -1] == 1 and y["mgp"][0, -1] == 1 and y["fgp"][0, -1] == 1
    y, _ = _run(rx, {}, [c], gids=[5], gpos=gpos)
    assert np.isnan(np.stack(list(y.values()))).all()


def test_nan_when_object_disappears_later(monkeypatch):
    c = (1, 7)
    rx = _rx(monkeypatch, {c: lambda f: OBJ})
    gpos = [({1: OBJ} if f <= F0 + 2 else {}) for f in range(AD.NF)]
    y, _ = _run(rx, {}, [c], gpos=gpos)
    for j, k in enumerate(PC.K):
        assert np.isnan(y["fcov0"][0, j]) == (k > 2), k
        assert np.isnan(y["send"][0, j]) == (k > 2), k


def test_obs_and_own_flags_come_from_labels_and_own_set(monkeypatch):
    c = (1, 7)
    labels = [[[] for _ in range(AD.NF)] for _ in range(5)]
    labels[0][F0 + 1] = [-1, 1]
    own = [(OBJ + [1.0, 0.0], np.array([0.1, 0.1]), 0.9)]
    rx = _rx(monkeypatch, {c: lambda f: OBJ}, own=own, labels=labels)
    y, _ = _run(rx, {}, [c])
    assert [float(v) for v in y["obs"][0]] == [float(k == 1) for k in PC.K]
    assert (y["own"] == 1).all()
    assert (y["cov0"] == 1).all() and (y["held0"] == 0).all()             # own covers: proxy coverage always 1


def test_held_copy_of_other_object_is_not_coverage(monkeypatch):
    c, h = (1, 7), (2, 9)
    rx = _rx(monkeypatch, {c: lambda f: OBJ, h: lambda f: OBJ + [20.0, 0]})
    y, (d,) = _run(rx, {F0 - 4: h}, [c])
    assert (y["held0"] == 0).all() and (y["fcov0"][0, PC.K.index(0)] == 0)


# ----------------------------------------------------------------------------- (5) scene_rows: meta, executed, seeds
def test_scene_rows_meta_and_executed(monkeypatch):
    c, e = (1, 7), (2, 9)
    msgs = {c: lambda f: OBJ, e: lambda f: OBJ + [0.5, 0]}
    monkeypatch.setattr(P3, "own_set", lambda *a: [])
    monkeypatch.setattr(PD, "input_row", lambda *a, **k: np.zeros((len(PD.VARIANTS), len(PC.K), len(PD.IN_K))))
    T = np.arange(AD.NF) * 0.5
    scene = SimpleNamespace(T=T, objt_msg=lambda s, tid, f: (np.asarray(msgs[(s, tid)](f), float), np.zeros(2), VAR),
                            labels=[[[] for _ in range(AD.NF)] for _ in range(5)],
                            live=lambda s, f: {7: {"gt": 1}, 9: {"gt": 1}})
    gt = [(np.array([1]), OBJ[None].copy()) for _ in range(AD.NF)]
    groups = {(r, f): np.array([1]) for r in range(5) for f in range(AD.NF)}
    act = collections.defaultdict(dict)
    act[2][F0] = e
    seed = 3
    dec = [dict(di=0, r=2, f=F0, keys=[c, e], cis=[1, 2], evals=None, dU=None),
           dict(di=1, r=2, f=F0 + 1, keys=[], cis=[], evals=None, dU=None),
           dict(di=2, r=2, f=F0 + 2, keys=[c], cis=[1], evals=None, dU=None)]
    res = PC.scene_rows(scene, gt, set(), groups, None, [(4, seed, act, dec)], "R0", -100.0)
    meta, Y = res["meta"], res["Y"]
    assert meta.shape == (3, 8) and Y.shape == (3, len(PC.K), len(PC.TARGETS))
    assert meta[:, :3].tolist() == [[4, 0, 1], [4, 0, 2], [4, 2, 1]]
    assert meta[:, 3].tolist() == [2, 2, 2] and meta[:, 4].tolist() == [F0, F0, F0 + 2]
    assert meta[:, 5].tolist() == [1, 1, 1]
    assert meta[:, 7].tolist() == [0, 1, 0]                               # executed flag only for e at (2, F0)
    from planning2 import delay_actual
    assert meta[0, 6] == delay_actual(seed, F0, 1, 2) and meta[1, 6] == delay_actual(seed, F0, 2, 2)
    col = {t: i for i, t in enumerate(PC.TARGETS)}
    assert (Y[1, :, col["covL"]][np.array(PC.K) >= meta[1, 6]] == 1).all()   # version-1 contamination of the executed row
    assert (Y[1, :, col["gainL"]] == 0).all() and Y[1, -1, col["fgp"]] == 1


# ----------------------------------------------------------------------------- (6) lossy source path
def _write_chl(tmp, name, reg, src, seed, rows, act, dU):
    """rows [(r, f, ci, key)]"""
    meta = np.array([[r, f, ci, 0, 0, 0, 0] for r, f, ci, _ in rows], np.int32)
    L = np.zeros((len(rows), 4), np.float32)
    L[:, 2] = dU
    d = dict(meta=meta, keys=np.array([k for *_, k in rows], np.int64), act=np.array(act, np.int64).reshape(-1, 4),
             L=L, seed=seed)
    with gzip.open(tmp / f"chl_{reg}_{src}_{name}.pkl.gz", "wb") as fh:
        pickle.dump(d, fh)


def test_load_sources_chl_groups_by_consecutive_decision(monkeypatch, tmp_path):
    monkeypatch.setattr(PC, "SRC", "chl")
    monkeypatch.setenv("PRM_REG", "Li30")
    monkeypatch.setattr(CL, "OUT", tmp_path)
    rows = [(0, 3, 1, (1, 4)), (0, 3, 2, (2, 5)), (0, 4, 1, (1, 4)), (1, 3, 1, (3, 6))]
    _write_chl(tmp_path, "scene_0001", "Li30", "rand", 11, rows, [[0, 3, 2, 5], [1, 5, 3, 6]], [0.0, 1.0, -1.0, 2.0])
    out, reg = PC.load_sources("scene_0001")
    assert reg == "Li30" and len(out) == 1
    ai, seed, act, dec = out[0]
    assert ai == 1 and seed == 11                                          # q3u missing: rand keeps ai = 1
    assert act[0] == {3: (2, 5)} and act[1] == {5: (3, 6)}
    assert [(d["r"], d["f"]) for d in dec] == [(0, 3), (0, 4), (1, 3)]
    assert dec[0]["keys"] == [(1, 4), (2, 5)] and dec[0]["cis"] == [1, 2] and dec[0]["dU"] == [0.0, 1.0]
    assert dec[2]["keys"] == [(3, 6)] and dec[2]["dU"] == [2.0] and [d["di"] for d in dec] == [0, 1, 2]


def test_load_sources_chl_rejects_old_files_without_keys(monkeypatch, tmp_path):
    monkeypatch.setattr(PC, "SRC", "chl")
    monkeypatch.setenv("PRM_REG", "Li30")
    monkeypatch.setattr(CL, "OUT", tmp_path)
    with gzip.open(tmp_path / "chl_Li30_q3u_scene_0001.pkl.gz", "wb") as fh:
        pickle.dump(dict(meta=np.zeros((1, 7), np.int32), L=np.zeros((1, 4)), seed=1, act=np.zeros((0, 4))), fh)
    with pytest.raises(ValueError):
        PC.load_sources("scene_0001")


@pytest.mark.parametrize("reg", ["R0", "Li30", "Lb30"])
def test_check_dU_matches_hand_count_and_detects_errors(monkeypatch, reg):
    """object at OBJ, one candidate, no other messages: dU = number of frames at which the copy is held and fresh."""
    c = (1, 7)
    seed = _seed_arrived(reg)
    rx = _rx(monkeypatch, {c: lambda f: OBJ}, reg=reg, seed=seed)
    snaps, _ = PC.snapshots(rx.step, {}, AD.NF, ({}, [], []))
    lo, due, _ = CHM.packet(CHM.regime(reg), seed, F0, 1, 0)
    assert not lo
    dU = sum(1 for f in range(F0, AD.NF) if f >= due and rx.scene.T[f] - rx.scene.T[F0] <= C2.MEM_S)
    PC.check_dU(rx, snaps[F0], {}, F0, [c], [float(dU)], -100.0)
    with pytest.raises(AssertionError):
        PC.check_dU(rx, snaps[F0], {}, F0, [c], [float(dU + 1)], -100.0)


def _seed_arrived(reg):
    return next(x for x in range(2000) if not CHM.packet(CHM.regime(reg), x, F0, 1, 0)[0])


def test_lost_packet_row_has_delay_minus_one_and_no_send(monkeypatch):
    c = (1, 7)
    seed = next(x for x in range(2000) if CHM.packet(CHM.regime("Li30"), x, F0, 1, 0)[0])
    rx = _rx(monkeypatch, {c: lambda f: OBJ}, reg="Li30", seed=seed)
    y, dl = _run(rx, {F0: c}, [c])
    assert dl == [-1] and (y["send"] == 0).all() and (y["cov1"] == y["cov0"]).all()
    # the executed lost message: the factual replay contains nothing either (v1 and v2 agree: no contamination)
    assert (y["covL"] == y["cov0"]).all()


def test_r0_channel_equals_planning2_delay_actual():
    import planning2 as P2
    reg = CHM.regime("R0")
    for seed in (0, 1, 3, 254):
        for f in range(AD.NF):
            for s in range(5):
                for r in range(5):
                    lo, due, ack = CHM.packet(reg, seed, f, s, r)
                    assert not lo and due == f + P2.delay_actual(seed, f, s, r)
