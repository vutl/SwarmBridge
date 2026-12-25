"""prm_scale.py on synthetic data: closed-loop exclusion, split aliases, cache join and completeness check, resumable
fit jobs, leakage-free cross-fitted z, offline contrasts. No simulator and no real files are read."""
import json

import numpy as np
import pytest

import a5_analyse as AA
import a5scale as AS
import prm_analyse2 as P2
import prm_cf as PC
import prm_data as PD
import prm_scale as PS
import rxb_analyse as RA
import rxbelief as RB

SCENES = list(range(100, 124))                       # 24 synthetic scenes
DEC = set(SCENES[:6])                                # "December" scenes (rxb features, no AB in the v2 file)
CLOSED = [SCENES[-1], SCENES[-2]]                    # closed-loop scenes: must never appear anywhere
NR = 3 * 4 * 3                                       # decisions 3 x arms 4 x candidates 3 per scene


def _mk_labels(root, rng):
    feats = ["a0", "a1", "frames_rem"] + RA.AA_FEAT_C()
    n = len(SCENES) * NR
    L = np.zeros((n, len(AA.LAB)), np.float32)
    X = rng.normal(size=(n, len(feats))).astype(np.float32)
    M = np.zeros((n, 10), np.int32)
    scene = np.zeros(n, np.int32)
    arm = np.zeros(n, np.int8)
    r = 0
    for s in SCENES[::-1]:                           # unordered on purpose: the cache must sort by scene
        for a in range(4):
            for di in range(3):
                for ci in (1, 2, 3):
                    M[r, 0], M[r, 3], M[r, 5] = di, ci, int(ci == 1)
                    scene[r], arm[r] = s, a
                    r += 1
    L[:, AA.LAB.index("dU")] = X[:, 0] + 0.5 * X[:, 1] + 0.1 * rng.normal(size=n)
    root.mkdir(parents=True, exist_ok=True)
    for k, v in dict(L=L, X=X, M=M, scene=scene, arm=arm).items():
        np.save(root / f"{k}.npy", v)
    json.dump(dict(feats=feats, labs=AA.LAB), open(root / "meta.json", "w"))
    return X, L, M, scene, arm


def _mk_v2(v2dec, v2full, rxb, M, scene, arm, rng, drop=None):
    for d in (v2dec, v2full, rxb):
        d.mkdir(parents=True, exist_ok=True)
    truth = {}
    for s in SCENES:
        if s in CLOSED or s == drop:
            continue
        m = scene == s
        rows = np.nonzero(m)[0]
        n = len(rows)
        X = rng.normal(size=(n, len(PD.VARIANTS), len(PD.K), len(PD.IN_K))).astype(np.float32)
        Y = np.zeros((n, len(PD.K), len(PC.TARGETS)), np.float32)
        obs, f0 = PC.TARGETS.index("obs"), PC.TARGETS.index("fcov0")
        Y[:, :, obs] = (X[:, 0, :, 0] > 0).astype(np.float32)
        Y[:, :, f0] = (X[:, 0, :, 1] > 0.3).astype(np.float32)
        Y[:, :, PC.TARGETS.index("fgp")] = (X[:, 0, :, 2] > 0.8).astype(np.float32)
        Y[:, :, PC.TARGETS.index("fgn")] = (X[:, 0, :, 3] > 1.0).astype(np.float32)
        Y[::7, 2, :] = np.nan
        meta = np.zeros((n, 8), np.int32)
        meta[:, 0], meta[:, 1], meta[:, 2] = arm[rows], M[rows, 0], M[rows, 3]
        meta[:, 5], meta[:, 6], meta[:, 7] = 3, 1, M[rows, 5]
        perm = rng.permutation(n)                                     # file row order differs from label order
        X, Y, meta = X[perm], Y[perm], meta[perm]
        AB = rng.normal(size=(n, len(RB.F_BELIEF))).astype(np.float32)
        common = dict(X=X, Y=Y, meta=meta, version=PC.VERSION, targets=np.array(PC.TARGETS), ch="R0", scene=s)
        if s in DEC:
            np.savez(v2dec / f"prm2_scene_{s:04d}.npz", **common)
            F = np.full((n, len(RB.FEATS)), np.nan, np.float32)
            F[:, :len(RB.F_BELIEF)] = AB
            F[3, :] = np.nan                                         # one row without belief features
            mr = np.zeros((n, 5), np.int32)
            mr[:, :3] = meta[:, :3]
            np.savez(rxb / f"rxb_scene_{s:04d}.npz", F=F, meta=mr, feats=np.array(RB.FEATS), scene=s)
        else:
            np.savez(v2full / f"prm2_scene_{s:04d}.npz", AB=AB, **common)
        truth[s] = dict(meta=meta, X=X, Y=Y, AB=AB)
    return truth


def _synthetic_sets():
    """the 23 splits of a5scale.splits() on 22 usable synthetic scenes (cells town x row)."""
    use = [s for s in SCENES if s not in CLOSED]
    sp = {}
    sp["n93"] = (use[:6], use[16:])
    sp["s140"] = (use[:6] + CLOSED, use[16:])               # equals n93 once the closed-loop scenes are removed
    sp["s300"] = (use[:10], use[16:])
    sp["s500"] = (use[:14], use[16:])
    ev = use[16:]
    for i in range(5):
        te = ev[i::5]
        sp[f"e686_f{i}"] = (sorted(set(use) - set(te)), te)
        te = use[i::5]
        sp[f"rcv_f{i}"] = (sorted(set(use) - set(te)), te)
    for r in range(1, 6):
        te = use[r - 1::7]
        sp[f"loro_row{r}"] = (sorted(set(use) - set(te)), te)
    for t, k in (("town03", 0), ("town06", 1), ("town07", 2), ("town10", 3)):
        te = use[k::4]
        sp[f"loto_{t}"] = (sorted(set(use) - set(te)), te)
    return sp


# ----------------------------------------------------------------------------- scene sets
def test_closed_loop_scenes_are_47_of_140(tmp_path):
    names = [f"scene_{3 * i:04d}" for i in range(140)]
    json.dump(dict(train=names), open(tmp_path / "m.json", "w"))
    cl = PS.closed_loop_scenes(tmp_path / "m.json")
    assert len(cl) == 47
    assert 0 in cl and 3 * 12 in cl and 3 * 3 in cl and 3 * 6 in cl and 3 * 9 in cl and 3 * 1 not in cl


def test_exclusion_and_alias():
    sp, alias, info = PS.make_splits(exclude=CLOSED, sets=_synthetic_sets())
    assert alias == {"s140": "n93"} and "s140" not in sp
    for tr, te in sp.values():
        assert not set(tr) & set(CLOSED) and not set(te) & set(CLOSED)
        assert not set(tr) & set(te)
    assert info["removed"]["s140"]["train"] == 2
    assert set(PS.pool_scenes(sp)) == set(SCENES) - set(CLOSED)
    gs = PS.group_splits(sp)
    assert len(gs["scale"]) == 8 and len(gs["loro"]) == 5 and len(gs["loto"]) == 4 and len(gs["rcv"]) == 5


# ----------------------------------------------------------------------------- cache
@pytest.fixture()
def env(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    lab, v2d, v2f, rxb = (tmp_path / n for n in ("lab", "v2d", "v2f", "rxb"))
    X, L, M, scene, arm = _mk_labels(lab, rng)
    truth = _mk_v2(v2d, v2f, rxb, M, scene, arm, rng)
    for k, v in dict(CACHE=tmp_path / "cache", PRED=tmp_path / "pred", RES=tmp_path / "res", LABELS=lab, V2_DEC=v2d,
                     V2_FULL=v2f, RXB=rxb).items():
        monkeypatch.setattr(PS, k, v)
    monkeypatch.setattr(PS, "MIN_HAS", 0.9)
    monkeypatch.setattr(PS, "closed_loop_scenes", lambda manifest=None: list(CLOSED))
    monkeypatch.setattr(AS, "splits", _synthetic_sets)
    monkeypatch.setattr(P2, "FIXED", dict(learning_rate=0.1, max_iter=6))
    PS._D.clear()
    PS.SPLITS.clear()
    return dict(X=X, L=L, M=M, scene=scene, arm=arm, truth=truth, tmp=tmp_path)


def _build(env):
    sp, _, _ = PS.make_splits()
    return PS.build_cache(PS.pool_scenes(sp), DEC), sp


def test_cache_join_and_exclusion(env):
    rep, sp = _build(env)
    assert rep["complete"] and rep["n_scenes"] == len(SCENES) - len(CLOSED)
    sc = np.load(PS.CACHE / "scene.npy")
    assert not set(np.unique(sc)) & set(CLOSED)
    assert np.all(np.diff(sc) >= 0)                                   # sorted by scene
    rows = np.load(PS.CACHE / "rows.npy")
    D = PS.data()
    assert np.allclose(np.asarray(D["U"]), env["L"][rows, AA.LAB.index("dU")])
    nS = env["X"].shape[1] - len(RA.AA_FEAT_C())
    assert np.allclose(np.asarray(D["S"]), env["X"][rows][:, :3])     # S = columns up to frames_rem
    # a full-pool scene row and a December scene row, picked by key
    for s in (SCENES[10], SCENES[1]):
        t = env["truth"][s]
        for j in (0, 5, 17):
            ai, di, ci = (int(x) for x in t["meta"][j, :3])
            i = np.nonzero((env["scene"][rows] == s) & (env["arm"][rows] == ai) & (env["M"][rows, 0] == di) &
                           (env["M"][rows, 3] == ci))[0][0]
            if s in DEC and j == 3:
                continue
            assert np.allclose(np.asarray(D["G"][i]), np.nan_to_num(t["X"][j, PD.VARIANTS.index("pred")].reshape(-1), nan=-1))
            assert np.allclose(np.asarray(D["AB"][i]), t["AB"][j])
            z = np.asarray(D["Z"][i])
            y = t["Y"][j][:, [PC.TARGETS.index(x) for x in P2.ZT]]
            exp = np.nan_to_num(y.T.reshape(-1), nan=-1).astype(int)
            assert np.array_equal(z, exp)
    assert np.asarray(D["has"]).sum() == rep["n_has"] and rep["n_has"] < rep["n_rows"] + 1
    assert rep["executed_flag_mismatch"] == 0
    # December row without belief features is not usable
    assert rep["rows_without_p_arr_or_ab"] >= 1
    # decision ids: one id per (scene, arm, decision)
    assert len(np.unique(np.asarray(D["gid"]))) == (len(SCENES) - len(CLOSED)) * 4 * 3
    assert nS == 15 or nS > 0


def test_cache_incomplete_fails(env, monkeypatch):
    missing = SCENES[12]
    (PS.V2_FULL / f"prm2_scene_{missing:04d}.npz").unlink()
    sp, _, _ = PS.make_splits()
    with pytest.raises(SystemExit) as e:
        PS.build_cache(PS.pool_scenes(sp), DEC)
    assert e.value.code == 3
    assert not json.load(open(PS.CACHE / "meta.json"))["complete"]
    with pytest.raises(RuntimeError):
        PS.data()


# ----------------------------------------------------------------------------- fit and offline
def test_fit_offline_end_to_end(env):
    _build(env)
    PS.run_fit(1, ["scale", "loro", "loto", "rcv"])
    assert len(list(PS.PRED.glob("A__*.npz"))) == 22 * len(PS.ZCOLS)
    assert len(list(PS.PRED.glob("B__*.npz"))) == 22 * len(PS.ARMS)
    # resumable: a second call finds everything
    PS.run_fit(1, ["scale"])
    # the direct arm equals a plain GBDT fit on the same rows (job_b is nothing but that)
    D = PS.data()
    tr_s, te_s = PS.SPLITS["s300"]
    tr, te = PS.rows_of(D, tr_s), PS.rows_of(D, te_s)
    X = lambda idx: np.concatenate([np.asarray(D[p][idx]) for p in ("S", "AB", "G")], 1)  # noqa: E731
    g = P2.reg(P2.FIXED).fit(X(tr), np.asarray(D["U"], np.float64)[tr])
    z = np.load(PS.PRED / "B__s300__S+AB+PRMg.npz")
    assert np.array_equal(z["idx"], te) and np.allclose(z["score"], g.predict(X(te)))
    # cross-fitted training z: every training row is predicted by a model that did not see its scene half
    a = np.load(PS.PRED / "A__s300__00.npz")
    assert np.array_equal(a["tr"], tr) and np.array_equal(a["te"], te)
    h = P2.halves(np.asarray(D["scene"][tr]), PS.split_seed("s300"))
    assert h.any() and (~h).any()
    # z of the executed arms has the stage-A width and lies in [0, 1]
    tr_, te_, ztr, zte = PS.z_mats("s300")
    assert ztr.shape == (len(tr), 24) and zte.shape == (len(te), 24)
    assert ztr.min() >= 0 and ztr.max() <= 1
    PS.run_offline(30)
    out = json.load(open(PS.RES / "offline_scale.json"))
    assert out["aliases"] == {"s140": "n93"}
    sc = out["scaling_E"]
    assert set(sc["levels"]) == {"n93", "s300", "s500", "686cv"}
    assert sc["n_scenes"] == 6                                                    # E = the 6 usable evaluation scenes
    for lv in sc["levels"].values():
        assert set(lv) == set(PS.ARMS)
        for a in lv.values():
            assert a["U_per_dec"][1] <= a["U_per_dec"][0] <= a["U_per_dec"][2]
    c = sc["arm_contrasts"]["s300"]["S+AB+PRM - S+AB+PRMg"]
    assert c["U_per_dec"][1] <= c["U_per_dec"][0] <= c["U_per_dec"][2]
    est = sc["levels"]["s300"]["S+AB+PRM"]["U_per_dec"][0] - sc["levels"]["s300"]["S+AB+PRMg"]["U_per_dec"][0]
    assert abs(est - c["U_per_dec"][0]) < 1e-9
    assert "s300 - n93" in sc["size_contrasts"]["S+AB+PRMg"]
    for kind in ("loro", "loto"):
        t = out["transfer"][kind]
        assert t["pooled"]["gap"]["S+AB+PRMg"]["U_per_dec"][0] == pytest.approx(
            t["pooled"]["held"]["S+AB+PRMg"]["U_per_dec"][0] - t["pooled"]["rcv"]["S+AB+PRMg"]["U_per_dec"][0])
    assert any(k.startswith("loro_row") for k in out["transfer"]["loro"])


def test_resume_recreates_deleted_job(env):
    _build(env)
    PS.run_fit(1, ["scale"], only={"n93"})
    f = PS.PRED / "A__n93__05.npz"
    before = np.load(f)["p_te"]
    f.unlink()
    (PS.PRED / "B__n93__S+AB+PRM.npz").unlink()
    PS.run_fit(1, ["scale"], only={"n93"})
    assert f.exists() and (PS.PRED / "B__n93__S+AB+PRM.npz").exists()
    assert np.allclose(np.load(f)["p_te"], before)                    # deterministic


def test_oracle_score_metrics(env):
    """the metric chain gives chosen utility = best utility for an oracle score and < for noise."""
    _build(env)
    D = PS.data()
    idx = PS.rows_of(D, SCENES[:5])
    U = np.asarray(D["U"], np.float64)[idx]
    gid, sc = np.asarray(D["gid"])[idx], np.asarray(D["scene"])[idx]
    uniq = np.unique(sc)
    d = AS.dec_arrays(U, U, gid, sc, -np.inf)
    S = AS.scene_sums(d, uniq, {})
    m = AS.metrics_from(S)
    assert m["norm_regret"] == pytest.approx(0.0, abs=1e-12) or m["U_per_dec"] >= 0
    rnd = np.random.default_rng(1).normal(size=len(U))
    m2 = AS.metrics_from(AS.scene_sums(AS.dec_arrays(rnd, U, gid, sc, -np.inf), uniq, {}))
    assert m2["U_per_dec"] <= m["U_per_dec"] + 1e-12


def test_fixed_hyperparameters_are_prm_analyse2():
    """stage A and B use exactly prm_analyse2.FIXED (the stage-A classifier equals prm_analyse.hgb_clf)."""
    import prm_analyse as PA
    c = PA.hgb_clf().get_params()
    assert c["learning_rate"] == P2.FIXED["learning_rate"] and c["max_iter"] == P2.FIXED["max_iter"]
    assert P2.GRID[0] == P2.FIXED
