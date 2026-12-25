"""prm_lossy.py on synthetic chl label files and prm2 target files (the real file formats of chan_labels.py / prm_cf.py):
join of the rows, scene folds, the offline cross-validation engine, the deployment models (loadable by prm_policy), the
R0 control rows and the scene-disjointness check."""
import gzip
import json
import os
import pickle

os.environ.setdefault("RXB_NBOOT", "20")
os.environ.setdefault("PRM_JOBS", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import prm_analyse as PA  # noqa: E402
import prm_analyse2 as P2A  # noqa: E402
import prm_cf as PC  # noqa: E402
import prm_data as PD  # noqa: E402
import prm_lossy as PL  # noqa: E402

FEATS = ["a", "b", "c", "frames_rem", "d"]          # nS = 4
NS, NAB, NC = 4, 3, 2
SC = [12, 40, 77, 90, 130, 150]
NK, NIN = len(PD.K), len(PD.IN_K)


def _scene_rows(rng, reg, sc, ai):
    """decisions (r, f) with 2-4 candidates; returns the chl dict and the matching prm2 rows (X, Y, meta)."""
    meta, keys, X, F, C, L, zX, zY, zM = [], [], [], [], [], [], [], [], []
    ytj = {t: PC.TARGETS.index(t) for t in PL.ZT}
    for r in range(5):
        for f in range(3, 40, 4):
            nc = int(rng.integers(2, 5))
            for ci in range(1, nc + 1):
                s = rng.normal(size=NS + 1)
                g = rng.normal(size=(len(PD.VARIANTS), NK, NIN)).astype(np.float32)
                g[:, :, PD.IN_K.index("p_arr")] = 0.9
                if rng.random() < 0.05:
                    g[:, 0, PD.IN_K.index("p_arr")] = np.nan          # no forecast -> row dropped
                u = float(np.round(1.5 * s[0] + 0.5 * g[0, 0, 0] + rng.normal(0, 0.3)))
                meta.append([r, f, ci, 100 + ci, int(ci == 1), 0, 0])
                keys.append([int(rng.integers(0, 5)), int(rng.integers(0, 9))])
                X.append(s)
                F.append(rng.normal(size=NAB))
                C.append(rng.normal(size=NC))
                L.append([max(u, 0), max(-u, 0), u, 0.0])
                y = np.full((NK, len(PC.TARGETS)), np.nan, np.float32)
                for t, j in ytj.items():
                    y[:, j] = (rng.random(NK) < 0.3 + 0.2 * (s[0] > 0)).astype(np.float32)
                y[:, :] = np.where(rng.random((NK, 1)) < 0.1, np.nan, y)
                zX.append(g)
                zY.append(y)
                zM.append([ai, 0, ci, r, f, 1, 2, int(ci == 1)])
    chl = dict(meta=np.array(meta, np.int32), X=np.array(X, np.float32), F=np.array(F, np.float32),
               C=np.array(C, np.float32), L=np.array(L, np.float32), s_op=0.1, feats=FEATS,
               keys=np.array(keys, np.int64), act=np.zeros((0, 4), np.int64), seed=sc, scene=f"scene_{sc:04d}")
    npz = dict(X=np.array(zX, np.float32), Y=np.array(zY, np.float32), meta=np.array(zM, np.int32))
    return chl, npz


def _fixture(tmp_path, reg="Li30", scenes=SC, seed=0):
    rng = np.random.default_rng(seed)
    chl, prm = tmp_path / "chl", tmp_path / "prm"
    chl.mkdir(exist_ok=True)
    prm.mkdir(exist_ok=True)
    names = [f"scene_{s:04d}" for s in scenes]
    for n, sc in zip(names, scenes):
        parts = []
        for ai, src in enumerate(PL.SRCS):
            c, z = _scene_rows(rng, reg, sc, ai)
            with gzip.open(chl / f"chl_{reg}_{src}_{n}.pkl.gz", "wb") as fh:
                pickle.dump(c, fh)
            parts.append(z)
        cat = {k: np.concatenate([p[k] for p in parts]) for k in ("X", "Y", "meta")}
        np.savez_compressed(prm / f"prm2_{n}_{reg}.npz", **cat, K=np.array(PD.K), variants=np.array(PD.VARIANTS),
                            in_k=np.array(PD.IN_K), targets=np.array(PC.TARGETS), scene=sc, ch=reg, src="chl",
                            version=PC.VERSION, s_op=0.1)
    return names, chl, prm


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    monkeypatch.setattr(PA, "hgb_clf", lambda: HistGradientBoostingClassifier(max_iter=12, random_state=0))
    monkeypatch.setattr(PA, "hgb_reg", lambda: HistGradientBoostingRegressor(max_iter=12, random_state=0))
    monkeypatch.setitem(P2A.GRID[0], "max_iter", 12)
    monkeypatch.setattr(P2A, "JOBS", 1)
    monkeypatch.setattr(PL, "NF_FOLDS", 2)


def test_load_regime_join_and_columns(tmp_path):
    names, chl, prm = _fixture(tmp_path)
    d, info = PL.load_regime("Li30", names, chl, prm)
    assert info["unjoined"] == 0 and info["scenes"] == len(SC) and info["files"] == 2 * len(SC)
    assert info["joined"] == info["chl_rows"] and info["no_forecast"] > 0
    n = len(d["U"])
    assert n == info["joined"] - info["no_forecast"]
    assert d["S"].shape == (n, NS) and d["AB"].shape == (n, NAB) and d["C"].shape == (n, NC)
    assert d["G"].shape == (n, NK * NIN) and d["Y"].shape == (n, NK, len(PL.ZT))
    assert not np.isnan(d["G"]).any() and not np.isnan(d["S"]).any()
    # U is the third label column of the file, the row after the join is the same candidate (key r, f, ci)
    c = pickle.load(gzip.open(chl / "chl_Li30_q3u_scene_0012.pkl.gz", "rb"))
    m = (d["scene"] == 12) & (d["arm"] == 0)
    zx = np.load(prm / "prm2_scene_0012_Li30.npz")["X"][:len(c["L"]), PD.VARIANTS.index("pred"), 0, PD.IN_K.index("p_arr")]
    has = ~np.isnan(zx)
    assert m.sum() == has.sum() and np.allclose(d["U"][m], c["L"][has, 2])
    assert np.allclose(d["S"][m], c["X"][has][:, :NS]) and np.allclose(d["AB"][m], c["F"][has])
    assert len(np.unique(d["gid"])) == len({(s, a, r, f) for s, a, r, f in zip(d["scene"], d["arm"], d["r"], d["f"])})


def test_join_is_by_key_not_by_position(tmp_path):
    """shuffled prm2 rows give the same dataset (join key arm, r, f, ci)"""
    names, chl, prm = _fixture(tmp_path)
    a, _ = PL.load_regime("Li30", names, chl, prm)
    z = dict(np.load(prm / "prm2_scene_0040_Li30.npz"))
    p = np.random.default_rng(1).permutation(len(z["meta"]))
    for k in ("X", "Y", "meta"):
        z[k] = z[k][p]
    np.savez_compressed(prm / "prm2_scene_0040_Li30.npz", **z)
    b, _ = PL.load_regime("Li30", names, chl, prm)
    for k in ("G", "Y", "U", "S", "AB"):
        assert np.array_equal(np.nan_to_num(a[k], nan=-7), np.nan_to_num(b[k], nan=-7)), k


def test_strict_failures(tmp_path):
    names, chl, prm = _fixture(tmp_path)
    os.remove(prm / "prm2_scene_0090_Li30.npz")
    with pytest.raises(SystemExit):
        PL.load_regime("Li30", names, chl, prm)
    d, info = PL.load_regime("Li30", names, chl, prm, strict=False)
    assert info["missing_prm"] == ["scene_0090"] and info["scenes"] == len(SC) - 1
    # a target file of another regime or version is rejected
    sub = tmp_path / "other"
    sub.mkdir()
    names2, chl2, prm2 = _fixture(sub, "Lb30")
    for p in prm2.glob("prm2_*_Lb30.npz"):                  # regime Lb30 files presented as Li30
        p.rename(p.with_name(p.name.replace("Lb30", "Li30")))
    for p in chl2.glob("chl_Lb30_*"):
        p.rename(p.with_name(p.name.replace("Lb30", "Li30")))
    with pytest.raises(ValueError):
        PL.load_regime("Li30", names2, chl2, prm2)


def test_unjoined_rows_fail(tmp_path):
    names, chl, prm = _fixture(tmp_path)
    z = dict(np.load(prm / "prm2_scene_0012_Li30.npz"))
    for k in ("X", "Y", "meta"):
        z[k] = z[k][:-3]
    np.savez_compressed(prm / "prm2_scene_0012_Li30.npz", **z)
    with pytest.raises(SystemExit):
        PL.load_regime("Li30", names, chl, prm)
    _, info = PL.load_regime("Li30", names, chl, prm, strict=False)
    assert info["unjoined"] == 3


def test_folds_never_split_a_scene():
    names = [f"scene_{s:04d}" for s in SC]
    fo = PL.fold_of(names, 2)
    assert sorted(fo) == sorted(SC) and set(fo.values()) == {0, 1}
    assert abs(sum(v == 0 for v in fo.values()) - sum(v == 1 for v in fo.values())) <= 1
    assert PL.fold_of(names[::-1], 2) == fo


def test_disjointness_helper():
    ok = PL.check_disjoint(["scene_0056", "scene_0074"], ["scene_0000"], ["scene_0003"])
    assert ok["disjoint"] and ok["n_closed"] == 2
    bad = PL.check_disjoint(["scene_0056", "scene_0074"], ["scene_0000"], ["scene_0074"])
    assert not bad["disjoint"] and bad["overlap"] == ["scene_0074"]


def test_closed_loop_selection_matches_coverage2(tmp_path):
    names = [f"scene_{i:04d}" for i in range(60)]
    tb = tmp_path / "tb.json"
    json.dump({n: [0.0] for n in names if n != "scene_0005"}, open(tb, "w"))
    gt = tmp_path / "gt.npz"
    np.savez(gt, a=np.array([[int(n.split("_")[1]), 1, 0, 0.0, 0.0] for n in names]))
    des, oof = PL.closed_loop_scenes(str(tb), str(gt))
    have = [n for n in names if n != "scene_0005"]
    assert des == sorted(have[0::12])
    assert oof == sorted(set(have[3::12]) | set(have[6::12]) | set(have[9::12]))


def test_offline_end_to_end(tmp_path, monkeypatch):
    names, chl, prm = _fixture(tmp_path)
    monkeypatch.setattr(PL, "CHL", chl)
    monkeypatch.setattr(PC, "OUT", prm)
    monkeypatch.setattr(PL, "RES", tmp_path / "res")
    out = PL.offline("Li30", scenes=names, tune=False, r0=False)
    j = json.load(open(tmp_path / "res/offline_Li30.json"))
    assert j["n_scenes"] == len(SC) and j["folds"] == 2
    assert set(P2A.ARMS) <= set(j["fixed"]["curves"]) and "oracle" in j["fixed"]["curves"]
    q = "0.3"
    # a planted signal in S: S beats nothing-better-than-oracle, oracle >= S, S+C diagnostic present
    cur = j["fixed"]["curves"]
    assert cur["oracle"][q]["U"] >= cur["S"][q]["U"] >= -1e-9
    assert "S+AB+PRMg+PRM - S+AB+PRMg" in j["fixed"]["contrasts"]
    assert "obs@0" in j["prediction"] and "fgp@6" in j["prediction"]
    assert set(P2A.ARMS) <= set(j["fixed"]["at_thr"]) and "S@R0" not in cur
    assert (tmp_path / "prm" / "offline_curves_Li30.npz").exists()


def test_train_models_load_in_prm_policy(tmp_path, monkeypatch):
    import prm_policy as PP
    names, chl, prm = _fixture(tmp_path)
    monkeypatch.setattr(PL, "CHL", chl)
    monkeypatch.setattr(PC, "OUT", prm)
    monkeypatch.setattr(PP, "MODELS", tmp_path / "models")
    monkeypatch.setattr(PP, "THR", tmp_path / "thr.json")
    monkeypatch.setattr(PP, "_M", {})
    thr = PL.train("Li30", scenes=names)
    j = json.load(open(tmp_path / "thr.json"))
    assert set(PP.RULES2) <= set(j["thresholds"]) and j["regime"] == "Li30"
    assert all(len(j["thresholds"][r]) == len(PP.RATES) for r in PP.RULES2)
    for r in PP.RULES2:                                      # higher rate -> lower threshold
        t = j["thresholds"][r]
        assert all(a >= b - 1e-12 for a, b in zip(t, t[1:])), (r, t)
    A = pickle.load(open(tmp_path / "models/stage_a.pkl", "rb"))
    assert A["train_ch"] == "Li30" and A["version"] == PC.VERSION and A["nS"] == NS and A["n_ab"] == NAB
    assert A["n_g"] == NK * NIN and len(A["cols"]) == len(PL.ZT) * NK
    for rule in PP.RULES2:                                   # the exact path prm_policy.action takes
        Ah, g = PP._load(rule)
        d, _ = PL.load_regime("Li30", names, chl, prm)
        S, AB, G = d["S"][:20], d["AB"][:20], d["G"][:20]
        Z = None
        if rule in PP.Z_RULES:
            XA = np.c_[S, AB, G]
            Z = np.column_stack([Ah["models"][c].predict_proba(XA)[:, 1] for c in Ah["cols"]])
        sc = g.predict(PP.design(S, AB, G, Z, rule))
        assert sc.shape == (20,) and np.isfinite(sc).all()
    # matched-rate thresholds: the fraction of decisions whose best score exceeds the threshold of the highest rate
    d, _ = PL.load_regime("Li30", names, chl, prm)
    assert abs(j["thresholds"]["_mean_bits"] - d["bits"].mean()) < 1e-9


def _fake_pair5(tmp_path, names, rng):
    """minimal pair5 label files (two source arms) with the structure a5_analyse.labels_file reads."""
    import a5data as AD
    import rxbelief as RB
    pdir = tmp_path / "pair5"
    pdir.mkdir()
    for n in names:
        for a in PL.R0_FILES:
            decs = []
            for di in range(6):
                nc = int(rng.integers(2, 4))
                ev = lambda tp: [np.array([[0.9, 0.0, 4.0, 1.0, 0.0]] * tp, float).reshape(-1, 5)] * 2  # noqa: E731
                decs.append(dict(evals=[ev(1)] + [ev(int(rng.integers(0, 3))) for _ in range(nc)],
                                 keys=[None] + [(int(rng.integers(0, 5)), int(rng.integers(0, 9))) for _ in range(nc)],
                                 flags=[set()] + [{"short"} for _ in range(nc)], traces=[np.zeros((0, 4))] * (nc + 1),
                                 X=np.zeros((nc + 1, len(AD.FEATS)), np.float32), bits=[0] + [120] * nc, r=di % 5,
                                 f=3 + di, executed=None))
            with gzip.open(pdir / f"pair5_{a}_{n}.pkl.gz", "wb") as fh:
                pickle.dump(dict(scene=n, off=1, arm=RB.ARMS.index(a), decisions=decs, feats=list(AD.FEATS), si=0), fh)
    return pdir


def test_r0_control_rows(tmp_path, monkeypatch):
    names = [f"scene_{s:04d}" for s in SC[:3]]
    rng = np.random.default_rng(3)
    pdir = _fake_pair5(tmp_path, names, rng)
    np.savez(tmp_path / "labels.npz", s_op=0.5)
    monkeypatch.setenv("A5_CACHE", str(tmp_path / "labels.npz"))
    import rxbelief as RB
    # R0 prm2 files for the first scene only (rows keyed arm, di, ci)
    prm0 = tmp_path / "prm0"
    prm0.mkdir()
    zr = []
    for a in PL.R0_FILES:
        d = pickle.load(gzip.open(pdir / f"pair5_{a}_{names[0]}.pkl.gz", "rb"))
        for di, dec in enumerate(d["decisions"]):
            for ci in range(1, len(dec["keys"])):
                zr.append([RB.ARMS.index(a), di, ci, dec["r"], dec["f"], 1, 2, 0])
    n = len(zr)
    X = np.random.default_rng(0).normal(size=(n, len(PD.VARIANTS), NK, NIN)).astype(np.float32)
    np.savez(prm0 / f"prm2_{names[0]}.npz", X=X, Y=np.zeros((n, NK, len(PC.TARGETS)), np.float32),
             meta=np.array(zr, np.int32), AB=np.ones((n, NAB), np.float32), version=PC.VERSION, ch="R0")
    a0, p0 = PL.load_r0(names, pdir, prm0)
    assert len(np.unique(a0["scene"])) == 3 and a0["S"].shape[1] == FEATS_NS()
    assert p0 is not None and set(np.unique(p0["scene"])) == {int(names[0].split("_")[1])}
    assert p0["AB"].shape[1] == NAB and p0["G"].shape[1] == NK * NIN and len(p0["U"]) == n
    # rows of the prm set are a subset of the all-rows set (same scene, same U multiset)
    assert sorted(p0["U"].tolist()) == sorted(a0["U"][a0["scene"] == p0["scene"][0]].tolist())


def FEATS_NS():
    import a5data as AD
    return AD.FEATS.index("frames_rem") + 1
