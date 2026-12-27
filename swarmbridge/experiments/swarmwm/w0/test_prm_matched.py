"""prm_matched.py: scene sets, the matched datasets, deployment models through the shared training path, the matched offline
contrast, arm renaming / report specification, the label comparison. Synthetic files in the real formats (fixtures of
test_prm_lossy.py)."""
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
import prm_matched as PM  # noqa: E402
import test_prm_lossy as TL  # noqa: E402
from plan2_analyse import family  # noqa: E402


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    monkeypatch.setattr(PA, "hgb_clf", lambda: HistGradientBoostingClassifier(max_iter=12, random_state=0))
    monkeypatch.setattr(PA, "hgb_reg", lambda: HistGradientBoostingRegressor(max_iter=12, random_state=0))
    monkeypatch.setitem(P2A.GRID[0], "max_iter", 12)
    monkeypatch.setattr(P2A, "JOBS", 1)
    monkeypatch.setattr(PL, "NF_FOLDS", 2)


# ----------------------------------------------------------------------------- scenes
def test_a5_scenes_are_the_complement_of_the_closed_loop(tmp_path):
    names = [f"scene_{i:04d}" for i in range(0, 300, 2)]
    tb = tmp_path / "tb.json"
    json.dump({n: [0.0] for n in names}, open(tb, "w"))
    gt = tmp_path / "gt.npz"
    np.savez(gt, a=np.array([[int(n.split("_")[1]), 1, 0, 0.0, 0.0] for n in names]))
    a5, all_names = PM.a5_scenes(str(tb), str(gt))
    des, oof = PL.closed_loop_scenes(str(tb), str(gt))
    assert all_names == names
    assert set(a5).isdisjoint(des) and set(a5).isdisjoint(oof)
    assert set(a5) | set(des) | set(oof) == set(names)
    assert a5 == sorted(set().union(*[names[o::12] for o in (1, 2, 4, 5, 7, 8, 10, 11)]))


# ----------------------------------------------------------------------------- training path
def _lossy_data(tmp_path, reg="Li30", scenes=TL.SC):
    names, chl, prm = TL._fixture(tmp_path, reg, scenes)
    d, _ = PL.load_regime(reg, names, chl, prm)
    return names, d


def test_train_dataset_reproduces_prm_lossy_train(tmp_path, monkeypatch):
    """the shared training path gives the same thresholds and models as prm_lossy.train on the same rows"""
    import prm_policy as PP
    names, chl, prm = TL._fixture(tmp_path)
    monkeypatch.setattr(PL, "CHL", chl)
    monkeypatch.setattr(PC, "OUT", prm)
    monkeypatch.setattr(PP, "MODELS", tmp_path / "m_ref")
    monkeypatch.setattr(PP, "THR", tmp_path / "t_ref.json")
    monkeypatch.setattr(PP, "_M", {})
    ref = PL.train("Li30", scenes=names)
    d, _ = PL.load_regime("Li30", names, chl, prm)
    thr = PM.train_dataset(d, PP.RULES2, tmp_path / "m_new", tmp_path / "t_new.json", "Li30")
    assert set(thr) == set(ref)
    for k in ref:
        assert np.array_equal(np.array(ref[k], float), np.array(thr[k], float)), k
    # the module-level paths are restored and stage A is identical
    assert PP.MODELS == tmp_path / "m_ref" and not PP._T
    a, b = (pickle.load(open(p / "stage_a.pkl", "rb")) for p in (tmp_path / "m_ref", tmp_path / "m_new"))
    x = np.random.default_rng(0).normal(size=(5, a["nS"] + a["n_ab"] + a["n_g"]))
    for c in a["cols"][:4]:
        assert np.allclose(a["models"][c].predict_proba(x), b["models"][c].predict_proba(x))
    assert b["train_ch"] == "Li30"


def test_train_rules_ab2_servable(tmp_path, monkeypatch):
    """AB2 (S + AB) trains, has monotone thresholds and the model file the closed loop loads"""
    import prm_policy as PP
    names, d = _lossy_data(tmp_path)
    thr = PM.train_dataset(d, ("AB2", "ABPRMg"), tmp_path / "m", tmp_path / "t.json", "R0", dict(set="x"))
    t = thr["AB2"]
    assert len(t) == len(PP.RATES) and all(a >= b - 1e-12 for a, b in zip(t, t[1:]))
    j = json.load(open(tmp_path / "t.json"))
    assert j["rules"] == ["AB2", "ABPRMg"] and j["regime"] == "R0" and j["set"] == "x"
    assert (tmp_path / "m/AB2.pkl").exists() and (tmp_path / "m/stage_a.pkl").exists()
    monkeypatch.setattr(PP, "MODELS", tmp_path / "m")
    monkeypatch.setattr(PP, "_M", {})
    A, g = PP._load("AB2")
    S, AB = d["S"][:7], d["AB"][:7]
    assert np.isfinite(g.predict(PP.design(S, AB, None, None, "AB2"))).all() and A["train_ch"] == "R0"


# ----------------------------------------------------------------------------- R0 rows and the matched offline contrast
def _align(monkeypatch):
    """lossy fixture with the real sender-feature width of the pair5 files (14)"""
    import a5data as AD
    monkeypatch.setattr(TL, "NS", TL.FEATS_NS())
    monkeypatch.setattr(TL, "FEATS", list(AD.FEATS))


def _r0_fixture(tmp_path, names, ncand=3):
    """pair5 label files + R0 prm2 files with AB for all scenes (as prm_cf PRM_SRC=pair5_full writes them)"""
    import rxbelief as RB
    rng = np.random.default_rng(5)
    pdir = TL._fake_pair5(tmp_path, names, rng)
    prm0 = tmp_path / "prm0"
    prm0.mkdir()
    for n in names:
        zr, ab = [], []
        for a in PL.R0_FILES:
            d = pickle.load(gzip.open(pdir / f"pair5_{a}_{n}.pkl.gz", "rb"))
            for di, dec in enumerate(d["decisions"]):
                for ci in range(1, len(dec["keys"])):
                    zr.append([RB.ARMS.index(a), di, ci, dec["r"], dec["f"], 1, 2, 0])
                    ab.append(rng.normal(size=TL.NAB))
        k = len(zr)
        X = rng.normal(size=(k, len(PD.VARIANTS), TL.NK, TL.NIN)).astype(np.float32)
        X[:, :, :, PD.IN_K.index("p_arr")] = 0.9
        Y = (rng.random((k, TL.NK, len(PC.TARGETS))) < 0.3).astype(np.float32)
        np.savez(prm0 / f"prm2_{n}.npz", X=X, Y=Y, meta=np.array(zr, np.int32), AB=np.array(ab, np.float32),
                 version=PC.VERSION, ch="R0")
    np.savez(tmp_path / "labels.npz", s_op=0.5)
    return pdir, prm0


def test_load_sets_strict_and_audit(tmp_path, monkeypatch):
    _align(monkeypatch)
    names = [f"scene_{s:04d}" for s in TL.SC]
    _, chl, prm = TL._fixture(tmp_path, "Li30", TL.SC)
    pdir, prm0 = _r0_fixture(tmp_path, names)
    monkeypatch.setenv("A5_CACHE", str(tmp_path / "labels.npz"))
    cfg = PM.Cfg("32", scenes=names, chl=chl, prm=prm, r0=prm0, pair=pdir)
    lo, r0, info = PM.load_sets(cfg, "Li30")
    assert len(np.unique(r0["scene"])) == len(names) and r0["AB"].shape[1] == lo["AB"].shape[1]
    assert r0["S"].shape[1] == lo["S"].shape[1] and r0["G"].shape[1] == lo["G"].shape[1]
    a = PM.audit_one(r0)
    assert a["scenes"] == len(names) and a["rows"] == len(r0["U"]) and set(a["rows_per_source"]) == {"1", "2"}
    # an R0 scene without its prm2 file is a failure, not a silent drop
    os.remove(prm0 / f"prm2_{names[2]}.npz")
    with pytest.raises(SystemExit):
        PM.load_r0_only(cfg)
    with pytest.raises(SystemExit):
        PM.load_r0_only(cfg)


def test_offline_matched_contrast_end_to_end(tmp_path, monkeypatch):
    _align(monkeypatch)
    names = [f"scene_{s:04d}" for s in TL.SC]
    _, chl, prm = TL._fixture(tmp_path, "Li30", TL.SC)
    pdir, prm0 = _r0_fixture(tmp_path, names)
    monkeypatch.setenv("A5_CACHE", str(tmp_path / "labels.npz"))
    monkeypatch.setattr(PM, "RES", tmp_path / "res")
    monkeypatch.setattr(PM, "WM", tmp_path / "wm")
    monkeypatch.setattr(PL, "RES", tmp_path / "lres")                     # restored by run_offline
    cfg = PM.Cfg("93", scenes=names, chl=chl, prm=prm, r0=prm0, pair=pdir)
    old = (PL.RES, PL.CHL, PL.R0DIR, PL.PAIRF, PC.OUT, PL.load_regime)
    js = PM.run_offline(cfg, "Li30")
    assert (PL.RES, PL.CHL, PL.R0DIR, PL.PAIRF, PC.OUT, PL.load_regime) == old
    assert js["r0"]["rows_prm"] > 0 and js["n_scenes"] == len(names)
    tab = PM.offline_table(js)
    assert set(tab["rules"]) == set(PM.OFF_ARM)
    for rl in ("AB2", "ABPRMg", "HYB2"):
        r = tab["rules"][rl]
        for q in js["qs"]:
            c = r["contrast"][str(q)]
            assert c["lo"] <= c["est"] <= c["hi"]
            assert r["levels"][str(q)]["r0"] is not None
    assert "lossy" in tab["hyb2_minus_abprmg"] and "r0" in tab["hyb2_minus_abprmg"]
    # no file of the real dirs was touched: curves and json are under the temporary roots
    assert (tmp_path / "wm/offline_curves_93/offline_curves_Li30.npz").exists()
    assert (tmp_path / "res/offline_93/offline_Li30.json").exists()
    assert not (prm / "offline_curves_Li30.npz").exists()


def test_offline_table_from_stored_structure():
    q = ["0.05", "0.1"]
    cur = {a: {x: {"U": 0.1 * i + float(x)} for x in q} for i, a in enumerate(["S", "S+AB", "S+AB+PRMg", "S+AB+PRMg+PRM"])}
    cur.update({a + "@R0": {x: {"U": 0.0} for x in q} for a in ["S", "S+AB", "S+AB+PRMg", "S+AB+PRMg+PRM"]})
    con = {"S+AB - S+AB@R0": {"0.05": [0.1, -0.1, 0.3], "0.1": [-0.2, -0.3, -0.05]},
           "S+AB+PRMg+PRM - S+AB+PRMg": {"0.05": [0.0, -0.1, 0.1], "0.1": [0.0, -0.1, 0.1]}}
    js = dict(ch="Li30", n_scenes=32, n_rows=10, n_dec=5, folds=4, qs=[0.05, 0.1], r0={}, fixed=dict(curves=cur, contrasts=con))
    t = PM.offline_table(js)
    c = t["rules"]["AB2"]["contrast"]
    assert not c["0.05"]["ci_excludes_0"] and c["0.1"]["ci_excludes_0"]
    assert t["hyb2_minus_abprmg"]["lossy"]["0.05"]["est"] == 0.0 and "ABPRMg" in t["rules"]


# ----------------------------------------------------------------------------- arm renaming and the report spec
def _fake_chunk(base, rule, suffix_thr=("0.1", "0.2"), reg="Li30", scenes=("scene_0000", "scene_0012")):
    arms = [f"a5-prm_{rule}-T{t}-Rc0.1-CH{reg}-Vack" for t in suffix_thr]
    j = base / f"closed_{reg}_design_{rule}.json"
    j.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(scenes=len(scenes), p_target=0.6, p_target_from=arms[0], arms={a: {"AP": 0.1} for a in arms},
                   contrasts={}), open(j, "w"))
    dump = base / f"{j.stem}.pkl.gz"
    with gzip.open(dump, "wb") as fh:
        pickle.dump({i: {a: dict(bits=10, rx_time=5.0) for a in arms} for i, _ in enumerate(scenes)}, fh)
    act = base / "act"
    act.mkdir(exist_ok=True)
    for s in scenes:
        for a in arms:
            json.dump(dict(scene=s, arm=a, ch=reg, n_sent=10, n_delivered=7, n_acked=6, ack_bits=96, bits=1000,
                           gospa_reach=[[1, 2, 3]] * 50), open(act / f"{s}_{a}.json", "w"))
    return dict(json=j, dump=dump, actions=act)


def test_rename_makes_distinct_families(tmp_path):
    c = _fake_chunk(tmp_path / "a", "ABPRMg")
    PM.rename(c["json"], c["dump"], c["actions"], tmp_path / "o.json", tmp_path / "o.pkl.gz", tmp_path / "oa", "r93")
    J = json.load(open(tmp_path / "o.json"))
    arms = list(J["arms"])
    assert all(a.startswith("a5-prm_ABPRMg_r93-T") for a in arms) and J["p_target_from"] in arms
    assert {family(a) for a in arms} == {"a5-prm_ABPRMg_r93-Rc0.1-CHLi30-Vack"}
    assert family("a5-prm_ABPRMg-T0.1-Rc0.1-CHLi30-Vack") != family(arms[0])
    per = pickle.load(gzip.open(tmp_path / "o.pkl.gz", "rb"))
    assert set(per[0]) == set(arms) and per[1][arms[0]]["bits"] == 10
    files = sorted(os.listdir(tmp_path / "oa"))
    assert len(files) == 4 and all("_r93-" in f for f in files)
    a = json.load(open(tmp_path / "oa" / files[0]))
    assert a["n_sent"] == 10 and "gospa_reach" not in a and a["arm"].startswith("a5-prm_ABPRMg_r93-")
    assert PM.ren_arm("q3u-T9.21-Rc0.1", "x") == "q3u-T9.21-Rc0.1"        # non-PRM arms are untouched


def _layout(tmp_path, monkeypatch, with_lossy=True, with_mine=True):
    """a fake flags / files layout of all chains the report reads"""
    R = tmp_path / "root"
    for n in ("CF", "XF", "CTL", "LOSSY_RUN", "FRZ_RUN"):
        monkeypatch.setattr(PM, n, R / n)
    monkeypatch.setattr(PM, "ROOT", R)
    monkeypatch.setattr(PM, "WORK", tmp_path / "work")
    monkeypatch.setattr(PM, "LOSSY_WD", tmp_path / "work/lossy")
    monkeypatch.setattr(PM, "FRZ_WD", tmp_path / "work/frz")
    monkeypatch.setattr(PM, "RES", tmp_path / "res")
    monkeypatch.setattr(PM, "WM", tmp_path / "wm")
    reg, tag = "Li30", "design"
    (tmp_path / "res/flags").mkdir(parents=True)
    (tmp_path / "res/flags/repro_Li30.done").touch()
    (R / "CF").mkdir(parents=True)
    for c in PM.BASE_CHUNKS:
        (R / "CF" / f"closed_{reg}_{tag}_{c}.done").touch()
    for rl in ("ABPRMg", "HYB2"):                                      # frozen
        ch = _fake_chunk(tmp_path / "frz", rl)
        d = PM.frozen_chunk(reg, tag, rl)
        d["flag"].parent.mkdir(parents=True, exist_ok=True)
        d["flag"].touch()
        d["json"].parent.mkdir(parents=True, exist_ok=True)
        os.replace(ch["json"], d["json"])
        d["dump"].parent.mkdir(parents=True, exist_ok=True)
        os.replace(ch["dump"], d["dump"])
    for t, s in (("l", "32"), ("r", "32")):
        for rl in PM.RULES:
            use_lossy = with_lossy and t == "l" and rl in ("ABPRMg", "HYB2")
            if use_lossy:
                c = PM.lossy_chunk(reg, tag, rl)
            elif with_mine:
                c = PM.my_chunk(s, t, reg, tag, rl)
            else:
                continue
            ch = _fake_chunk(tmp_path / f"src_{t}{rl}", rl)
            for k in ("json", "dump"):
                c[k].parent.mkdir(parents=True, exist_ok=True)
                os.replace(ch[k], c[k])
            c["flag"].parent.mkdir(parents=True, exist_ok=True)
            c["flag"].touch()
    return reg, tag


def test_report_spec_families_and_pairs(tmp_path, monkeypatch):
    reg, tag = _layout(tmp_path, monkeypatch)
    spec, missing = PM.report_spec("32", reg, tag)
    assert missing == []
    fam = spec["fam"]
    assert {"S", "SAB", "SC", "q3u", "ABPRMg", "HYB2"} <= set(fam)
    assert set(spec["variants"]) == {f"{r}_{t}32" for r in PM.RULES for t in "lr"}
    assert len(set(fam.values())) == len(fam)                          # distinct families
    assert fam["HYB2_l32"] == "a5-prm_HYB2_l32-Rc0.1-CHLi30-Vack"
    assert "AB2_l32:AB2_r32" in spec["pairs"] and "ABPRMg_r32:SAB" in spec["pairs"] and "SC:HYB2_l32" in spec["pairs"]
    assert "HYB2_l32:ABPRMg_l32" in spec["pairs"] and "ABPRMg_r32:ABPRMg" in spec["pairs"]
    assert all(p.split(":")[0] in fam and p.split(":")[1] in fam for p in spec["pairs"])
    # lossy 32-scene ABPRMg / HYB2 come from the prm2_lossy.sh chunk, the others from this chain
    srcs = {Path_.name for Path_ in map(__import__("pathlib").Path, spec["json"])}
    assert not any("m32l_Li30_design_ABPRMg" in s for s in srcs)
    # renamed copies exist and carry the suffix
    J = json.load(open(tmp_path / "wm/ren/32l_Li30_design_AB2.json"))
    assert all("_l32-" in a for a in J["arms"])


def test_lossy_chunk_reused_only_after_repro(tmp_path, monkeypatch):
    reg, tag = _layout(tmp_path, monkeypatch)
    assert "lossy" in str(PM.variant_source("32", "l", reg, tag, "HYB2")["json"])
    assert PM.variant_source("32", "l", reg, tag, "AB2")["flag"].name.startswith("m32l_")
    os.remove(tmp_path / "res/flags/repro_Li30.done")
    assert PM.variant_source("32", "l", reg, tag, "HYB2") is None          # no repro: the lossy chunk is not used, own one missing
    assert PM.variant_source("93", "l", reg, tag, "HYB2") is None


def test_verify_r0_93(tmp_path, monkeypatch):
    monkeypatch.setattr(PM, "RES", tmp_path / "res")
    rng = np.random.default_rng(0)
    nd, rd = tmp_path / "new", tmp_path / "ref"
    nd.mkdir(), rd.mkdir()
    meta = np.array([[a, d, c, 0, 0, 1, 2, 0] for a in range(4) for d in range(3) for c in (1, 2)], np.int32)
    X = rng.normal(size=(len(meta), 2, 3)).astype(np.float32)
    Y = rng.normal(size=(len(meta), 2, 3)).astype(np.float32)
    Y[0, 0, 0] = np.nan
    np.savez(rd / "prm2_scene_0001.npz", X=X, Y=Y, meta=meta)
    keep = np.isin(meta[:, 0], PM.SRC_ARMS)
    np.savez(nd / "prm2_scene_0001.npz", X=X[keep], Y=Y[keep], meta=meta[keep], AB=np.zeros((keep.sum(), 2)))
    assert PM.verify_r0_93(nd, rd, ["scene_0001"]) is True
    X2 = X.copy()
    X2[np.nonzero(keep)[0][2], 0, 0] += 1
    np.savez(nd / "prm2_scene_0001.npz", X=X2[keep], Y=Y[keep], meta=meta[keep], AB=np.zeros((keep.sum(), 2)))
    assert PM.verify_r0_93(nd, rd, ["scene_0001"]) is False


def test_report_spec_missing_and_fallback(tmp_path, monkeypatch):
    reg, tag = _layout(tmp_path, monkeypatch, with_lossy=False)
    # no prm2_lossy chunk: the own l32 chunk is used (our _layout made it)
    spec, missing = PM.report_spec("32", reg, tag)
    assert missing == [] and "HYB2_l32" in spec["fam"]
    # set 93 has none of its chunks: all six variants are reported missing, the spec still lists the base families
    spec, missing = PM.report_spec("93", reg, tag)
    assert len(missing) == 2 * len(PM.RULES) and spec["variants"] == []
    assert spec["pairs"] == [p for p in spec["pairs"] if ":" in p]
    os.remove(PM.CF / f"closed_{reg}_{tag}_SAB.done")
    _, missing = PM.report_spec("32", reg, tag)
    assert "chan SAB" in missing


def test_best_variant_and_summary(tmp_path, monkeypatch):
    rates = [0.03, 0.09]
    levels = {v: {f"{r:.2f}": {"AP": x} for r in rates} for v, x in
              {"AB2_l32": 0.30, "AB2_r32": 0.31, "ABPRMg_l32": 0.35, "SC": 0.5}.items()}
    con = {}
    for r in rates:
        k = f"{r:.2f}"
        con[f"AB2_l32 - AB2_r32 @ {k}"] = {"AP": [-0.01, -0.03, 0.01], "G4_at_p": [0, 0, 0]}
        con[f"SC - ABPRMg_l32 @ {k}"] = {"AP": [0.15, 0.1, 0.2]}
        con[f"AB2_l32 - SAB @ {k}"] = {"AP": [0.02, 0.0, 0.04]}
    rep = dict(scenes=12, rates=rates, families={k: k for k in levels}, levels=levels, contrasts=con)
    assert PM.best_variant(rep, ["AB2_l32", "AB2_r32", "ABPRMg_l32", "nope"], "0.09") == "ABPRMg_l32"
    monkeypatch.setattr(PM, "RES", tmp_path)
    json.dump(rep, open(tmp_path / "report_32_Li30_design.json", "w"))
    out = PM.summary()
    row = out["reports"]["report_32_Li30_design"]["rates"]["0.09"]
    assert row["best"] == "ABPRMg_l32" and row["sc_minus_best"]["AP"] == [0.15, 0.1, 0.2]
    assert row["matched"]["AB2"]["AP"] == [-0.01, -0.03, 0.01] and row["vs_SAB"]["AB2_l32"] == [0.02, 0.0, 0.04]


# ----------------------------------------------------------------------------- label comparison
def _chl(rng, n=12):
    return dict(meta=np.c_[np.zeros(n), np.repeat(np.arange(3), n // 3), np.arange(n), np.full(n, 96), np.zeros((n, 3))].astype(np.int32),
                X=rng.normal(size=(n, 5)).astype(np.float32), F=rng.normal(size=(n, 3)).astype(np.float32),
                C=rng.normal(size=(n, 2)).astype(np.float32), L=rng.normal(size=(n, 4)).astype(np.float32),
                keys=rng.integers(0, 5, (n, 2)), act=np.array([[0, 0, 1, 2], [0, 2, 3, 4]], np.int64))


def test_compare_chl():
    rng = np.random.default_rng(0)
    ref = _chl(rng)
    assert PM.compare_chl({k: v.copy() for k, v in ref.items()}, ref)["ok"]
    bad = {k: v.copy() for k, v in ref.items()}
    bad["X"][3, 1] += 1e-6
    r = PM.compare_chl(bad, ref)
    assert not r["ok"] and not r["identical"]["X"] and r["identical"]["F"]
    # cut: only frames < cut are compared, labels are not
    cutn = {k: (v[ref["meta"][:, 1] < 2] if k != "act" else v[v[:, 1] < 2]).copy() for k, v in ref.items()}
    cutn["L"] = cutn["L"] + 1.0
    r = PM.compare_chl(cutn, ref, cut=2)
    assert r["ok"] and "L" not in r["identical"]
    cutn["keys"][0, 0] += 1
    assert not PM.compare_chl(cutn, ref, cut=2)["ok"]


def test_rules_ok_reports_current_policy():
    assert PM.rules_ok() in (True, False)                    # AB2 servable once prm_policy defines it; never raises
