"""prm_deploy.py on the synthetic cache of test_prm_scale.py (no simulator, no real files): scene sets and the closed-loop
exclusion, cache rows -> training matrices, deployment models equal an independent re-implementation of the train2 recipe
(cross-fitted z, threshold rule), file format loadable by prm_policy (new rule AB2, suffixed rule names), the comparison with
frozen models, and the serving path of prm_policy.action with stubbed inputs. Existing prm_policy behaviour is unchanged."""
import json
import pickle

import numpy as np
import pytest

import a5_analyse as AA  # noqa: F401
import prm_analyse as PA
import prm_analyse2 as P2A
import prm_cf as PC
import prm_data as PD
import prm_deploy as DP
import prm_policy as PP
import prm_scale as PS
from test_prm_scale import CLOSED, DEC, SCENES, _build, env  # noqa: F401  (env is a fixture)


@pytest.fixture()
def dep(env, monkeypatch, tmp_path):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    M = np.load(PS.LABELS / "M.npy")
    M[:, 4] = 96 + (np.arange(len(M)) % 3)                         # message bits (the real value is constant 96)
    np.save(PS.LABELS / "M.npy", M)
    monkeypatch.setattr(DP, "MANIFEST_FULL", tmp_path / "no_manifest.json")
    monkeypatch.setattr(PA, "hgb_clf", lambda: HistGradientBoostingClassifier(max_iter=10, random_state=0))
    monkeypatch.setattr(PA, "hgb_reg", lambda: HistGradientBoostingRegressor(max_iter=10, random_state=0))
    monkeypatch.setattr(P2A, "JOBS", 1)
    monkeypatch.setattr(PP, "_M", {})
    _build(env)
    return env


# ----------------------------------------------------------------------------- scene sets
def test_scene_sets_and_exclusion(dep):
    full, n93 = DP.scene_set("full"), DP.scene_set("n93c")
    use = [s for s in SCENES if s not in CLOSED]
    assert full == use and n93 == use[:6] and set(n93) == DEC
    assert not set(full) & set(CLOSED)
    assert DP.scene_set("n93c", dec=sorted(DEC)) == n93
    with pytest.raises(AssertionError):
        DP.scene_set("n93c", dec=sorted(DEC)[:-1] + [999])
    with pytest.raises(ValueError):
        DP.scene_set("s300")
    assert DP.check_scenes(full)["excluded_overlap"] == 0


def test_closed_loop_scene_refused(dep, tmp_path):
    with pytest.raises(AssertionError, match="closed-loop"):
        DP.check_scenes(DP.scene_set("full") + [CLOSED[0]])
    with pytest.raises(AssertionError, match="closed-loop"):
        DP.train("full", tmp_path / "m", tmp_path / "t.json", scenes=[SCENES[0], CLOSED[1]])
    assert not (tmp_path / "m").exists()


def test_manifest_train_list_enforced(dep, tmp_path):
    man = tmp_path / "man.json"
    json.dump(dict(train=[f"scene_{s:04d}" for s in SCENES[:10]], val=["scene_0500"]), open(man, "w"))
    assert DP.check_scenes(SCENES[:5], manifest=man)["in_train_list"]
    with pytest.raises(AssertionError, match="official train list"):
        DP.check_scenes(SCENES[8:12], manifest=man)


# ----------------------------------------------------------------------------- data
def test_load_rows_layout(dep):
    sc = DP.scene_set("n93c")
    d = DP.load_rows(sc)
    D = PS.data()
    idx = PS.rows_of(D, sc)
    n = len(idx)
    assert d["XA"].shape == (n, 3 + D["AB"].shape[1] + D["G"].shape[1]) and d["XA"].dtype == np.float32
    assert np.shares_memory(d["XA"], d["S"]) and np.shares_memory(d["XA"], d["G"])          # views, no copies
    assert np.array_equal(d["S"], np.asarray(D["S"][idx])) and np.array_equal(d["AB"], np.asarray(D["AB"][idx]))
    assert np.array_equal(d["G"], np.asarray(D["G"][idx]))
    assert set(np.unique(d["scene"])) == set(sc)
    # targets: cache int8 (-1 = undefined) -> NaN float, column c = (target, horizon)
    Z = np.asarray(D["Z"][idx])
    for c, (t, k) in enumerate(PS.ZCOLS):
        y = d["Y"][:, k, DP.ZT.index(t)]
        assert np.array_equal(np.isnan(y), Z[:, c] < 0) and np.array_equal(y[Z[:, c] >= 0], Z[Z[:, c] >= 0, c])
    assert np.isnan(d["Y"]).any()
    # mean bits of exactly these rows, dense decision ids = one per (scene, arm, decision)
    M = np.load(PS.LABELS / "M.npy")[np.load(PS.CACHE / "rows.npy")[idx], 4]
    assert d["mb"] == pytest.approx(float(M.mean())) and d["mb"] != 96.0
    assert d["gid"].max() + 1 == len(np.unique(d["gid"])) == len(sc) * 4 * 3


def test_s_nan_is_zero_as_in_train2(dep):
    S = np.load(PS.CACHE / "S.npy", mmap_mode="r+")
    S[3, 1] = np.nan
    S[4, 0] = np.inf
    S.flush()
    PS._D.clear()
    d = DP.load_rows(DP.scene_set("full"))
    assert np.isfinite(d["XA"]).all() and (d["S"] == 0).sum() >= 1 and (d["S"] == 1e6).sum() >= 1


def test_halves_match_train2_recipe():
    sc = np.repeat(np.array([40, 7, 19, 3, 88, 51, 12]), 5)
    us = np.unique(sc)
    half = set(np.random.default_rng(0).permutation(us)[:len(us) // 2].tolist())    # prm_policy.train2
    assert np.array_equal(DP._halves(sc), np.array([int(x) in half for x in sc]))


# ----------------------------------------------------------------------------- training: equals the train2 recipe
def _thr_rule(score, gid, mb):
    best = {}
    for s, g in zip(score, gid):
        best[g] = max(best.get(g, -np.inf), s)
    smax = np.array([best[g] for g in sorted(best)])
    row = []
    for rate in PP.RATES:
        q = min(rate * 1000 * 0.5 / mb, 1.0)
        row.append(float(np.quantile(smax, 1 - q)) if q < 1 else float(smax.min() - 1))
    return row


def test_train_matches_independent_recipe(dep, tmp_path):
    out, thr_path = tmp_path / "models", tmp_path / "thr.json"
    thr = DP.train("n93c", out, thr_path)
    d = DP.load_rows(DP.scene_set("n93c"))
    X64 = np.c_[d["S"], d["AB"], d["G"]].astype(np.float64)
    # independent cross-fitted z (two scene halves) and stage-A final models
    us = np.unique(d["scene"])
    half = set(np.random.default_rng(0).permutation(us)[:len(us) // 2].tolist())
    h = np.array([int(x) in half for x in d["scene"]])
    A = pickle.load(open(out / "stage_a.pkl", "rb"))
    assert A["version"] == PC.VERSION and A["train_ch"] == "R0" and A["variant"] == "pred" and len(A["cols"]) == 24
    assert A["nS"] == 3 and A["n_ab"] == d["AB"].shape[1] and A["n_g"] == d["G"].shape[1]
    Z = np.zeros((len(X64), 24))
    for c, (t, k) in enumerate(PS.ZCOLS):
        y = d["Y"][:, k, DP.ZT.index(t)]
        ok = ~np.isnan(y)
        for a_, b_ in ((h, ~h), (~h, h)):
            yy = y[a_ & ok].astype(int)
            Z[b_, c] = PP.fit_clf(X64[a_ & ok], yy).predict_proba(X64[b_])[:, 1]
        fin = PP.fit_clf(X64[ok], y[ok].astype(int)).predict_proba(X64[:50])[:, 1]
        assert np.allclose(A["models"][(t, k)].predict_proba(X64[:50])[:, 1], fin)
    ref_in = dict(AB2=np.c_[d["S"], d["AB"]], ABPRMg=X64, HYB2=np.c_[X64, Z])
    for rule, Xs in ref_in.items():
        g = pickle.load(open(out / f"{rule}.pkl", "rb"))
        assert g["rule"] == rule and g["version"] == PC.VERSION
        ref = PA.hgb_reg().fit(Xs, d["U"])
        s = ref.predict(Xs)
        assert np.allclose(g["model"].predict(Xs), s)
        assert np.allclose(thr[rule], _thr_rule(s, d["gid"], d["mb"]))
    j = json.load(open(thr_path))
    assert j["set"] == "n93c" and j["n_scenes"] == 6 and j["n_rows"] == len(d["U"]) and j["rules"] == list(DP.RULES_DEPLOY)
    assert j["thresholds"]["_mean_bits"] == pytest.approx(d["mb"]) and j["checks"]["excluded_overlap"] == 0
    assert set(j["peak_rss"]) == {"parent_mb", "largest_child_mb"} and j["row_order"] == "cache"
    assert not (out / "z_crossfit.tmp.npy").exists() and not DP._B
    for r in DP.RULES_DEPLOY:                                  # higher rate -> lower threshold
        t = j["thresholds"][r]
        assert len(t) == len(PP.RATES) and all(a >= b - 1e-12 for a, b in zip(t, t[1:])), (r, t)


def test_parallel_workers_give_the_same_models(dep, tmp_path, monkeypatch):
    a = DP.train("n93c", tmp_path / "m1", tmp_path / "t1.json")
    monkeypatch.setattr(P2A, "JOBS", 2)
    b = DP.train("n93c", tmp_path / "m2", tmp_path / "t2.json")
    assert a == b


def test_full_uses_all_pool_scenes_and_differs_from_n93c(dep, tmp_path):
    a = DP.train("full", tmp_path / "mf", tmp_path / "tf.json")
    b = DP.train("n93c", tmp_path / "mn", tmp_path / "tn.json")
    jf, jn = json.load(open(tmp_path / "tf.json")), json.load(open(tmp_path / "tn.json"))
    assert jf["n_scenes"] == len(SCENES) - len(CLOSED) and jn["n_scenes"] == 6 and jf["n_rows"] > jn["n_rows"]
    assert jf["scenes_sha1"] != jn["scenes_sha1"] and a["ABPRMg"] != b["ABPRMg"]


# ----------------------------------------------------------------------------- comparison with frozen models
def test_compare_identical_and_different(dep, tmp_path):
    DP.train("n93c", tmp_path / "m1", tmp_path / "t1.json")
    r = DP.compare(tmp_path / "m1", tmp_path / "t1.json", tmp_path / "m1", tmp_path / "t1.json", out=tmp_path / "c.json")
    assert r["differ_rules"] == [] and all(v["identical"] for v in r["rules"].values())
    assert all(x["decision_agreement"] == 1.0 for x in r["rules"]["HYB2"]["agreement"].values())
    DP.train("full", tmp_path / "m2", tmp_path / "t2.json")
    r2 = DP.compare(tmp_path / "m2", tmp_path / "t2.json", tmp_path / "m1", tmp_path / "t1.json", out=tmp_path / "c2.json")
    assert set(r2["differ_rules"]) == {"ABPRMg", "HYB2"}
    assert r2["rules"]["ABPRMg"]["max_abs_score_diff"] > 0 and json.load(open(tmp_path / "c2.json"))["n_rows"] == r2["n_rows"]


# ----------------------------------------------------------------------------- serving (prm_policy)
OLD_DESIGN = {"PRM": lambda S, AB, G, Z: np.c_[S, Z], "PRM2": lambda S, AB, G, Z: np.c_[S, Z],
              "PRMg": lambda S, AB, G, Z: np.c_[S, G], "ABPRM": lambda S, AB, G, Z: np.c_[S, AB, Z],
              "ABPRM2": lambda S, AB, G, Z: np.c_[S, AB, Z], "ABPRMg": lambda S, AB, G, Z: np.c_[S, AB, G],
              "HYB2": lambda S, AB, G, Z: np.c_[S, AB, G, Z]}


def test_existing_rules_unchanged():
    rng = np.random.default_rng(0)
    S, AB, G, Z = (rng.normal(size=(7, n)) for n in (3, 2, 4, 5))
    for rule, f in OLD_DESIGN.items():
        assert np.array_equal(PP.design(S, AB, G, Z, rule), f(S, AB, G, Z))
        assert PP.base_rule(rule) == rule
    assert np.array_equal(PP.design(S, AB, G, Z, "AB2"), np.c_[S, AB])
    with pytest.raises(ValueError):
        PP.design(S, AB, G, Z, "nonsense")
    assert PP.RULES == ("PRM", "PRMg", "ABPRM") and PP.RULES2 == ("PRMg", "ABPRMg", "PRM2", "ABPRM2", "HYB2")
    assert PP.Z_RULES == ("PRM", "ABPRM", "PRM2", "ABPRM2", "HYB2")


def test_base_rule_names():
    assert PP.base_rule("ABPRMgFull") == "ABPRMg" and PP.base_rule("HYB2N93") == "HYB2" and PP.base_rule("AB2Full") == "AB2"
    assert PP.base_rule("AB2") == "AB2"
    for r in ("PRM2", "ABPRM2", "PRMg", "xFull", "ABPRMFull", "Full"):          # not a deployable base: unchanged
        assert PP.base_rule(r) == r


def _stub_action(monkeypatch, models, rule, thr, calls):
    import chan_policy as CP
    import rxb_policy as RP
    monkeypatch.setattr(PP, "MODELS", models)
    monkeypatch.setattr(PP, "_M", {})
    monkeypatch.setattr(CP, "_features", lambda *a: (np.tile([0.3, -1.0, 2.0], (3, 1)), None))
    monkeypatch.setattr(CP, "_belief", lambda *a: np.tile(np.arange(len(CP.B_COLS) + 1, dtype=float)[None, :], (3, 1)))
    monkeypatch.setattr(RP, "_poses", lambda name: None)

    def row(*a):
        calls.append(a)
        return np.full((len(PD.VARIANTS), len(PD.K), len(PD.IN_K)), 0.5)
    monkeypatch.setattr(PD, "input_row", row)
    cands = [((1, i), None, None) for i in range(3)]

    class FC:
        pass
    fc = FC()
    fc.cands = [cands]

    class Scene:
        name = "scene_0000"
        T = np.arange(10) * 0.5
    return PP.action(Scene(), fc, None, None, None, 0, 4, rule, thr, 0, None), cands


def test_action_serves_suffixed_rules(dep, tmp_path, monkeypatch):
    import chan_policy as CP
    d = DP.load_rows(DP.scene_set("full"))
    # models whose inputs have the widths action() builds: S 3 + AB len(B_COLS) + G
    nab, ng = len(CP.B_COLS), len(PD.K) * len(PD.IN_K)
    rng = np.random.default_rng(1)
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    n = 300
    S, AB, G = rng.normal(size=(n, 3)), rng.normal(size=(n, nab)), rng.normal(size=(n, ng))
    XA = np.c_[S, AB, G]
    cols = list(PS.ZCOLS)
    stage = {c: HistGradientBoostingClassifier(max_iter=5, random_state=0).fit(XA, (rng.random(n) < 0.4).astype(int)) for c in cols}
    Z = np.column_stack([stage[c].predict_proba(XA)[:, 1] for c in cols])
    out = tmp_path / "m"
    out.mkdir()
    pickle.dump(dict(cols=cols, models=stage, variant="pred", nS=3, n_ab=nab, n_g=ng, train_ch="R0", version=PC.VERSION),
                open(out / "stage_a.pkl", "wb"))
    U = rng.normal(size=n)
    for rule, X in (("AB2", np.c_[S, AB]), ("ABPRMg", XA), ("HYB2", np.c_[XA, Z])):
        g = HistGradientBoostingRegressor(max_iter=5, random_state=0).fit(X, U)
        pickle.dump(dict(rule=rule, model=g, version=PC.VERSION), open(out / f"{rule}.pkl", "wb"))
    for name in ("AB2", "AB2Full", "AB2N93", "ABPRMg", "ABPRMgFull", "HYB2Full", "HYB2N93"):
        calls = []
        base = PP.base_rule(name)
        a, cands = _stub_action(monkeypatch, out, name, -1e9, calls)
        assert a in cands                                                    # threshold below every score -> a send
        assert (len(calls) == 0) == (base == "AB2") and (base == "AB2" or len(calls) == 3)    # AB2 needs no geometry
        a2, _ = _stub_action(monkeypatch, out, name, 1e9, [])
        assert a2 is None                                                    # threshold above -> SKIP
        # same candidate as the explicit scoring of the base rule
        Sx = np.tile([0.3, -1.0, 2.0], (3, 1))
        ABx = np.tile(np.arange(nab + 1, dtype=float)[None, :], (3, 1))[:, CP.B_COLS]
        Gx = np.full((3, ng), 0.5)
        Zx = np.column_stack([stage[c].predict_proba(np.c_[Sx, ABx, Gx])[:, 1] for c in cols]) if base in PP.Z_RULES else None
        g = pickle.load(open(out / f"{base}.pkl", "rb"))["model"]
        sc = g.predict(PP.design(Sx, ABx, Gx, Zx, base))
        assert a == cands[int(np.argmax(sc))]
    with pytest.raises(ValueError, match="unknown PRM rule"):
        _stub_action(monkeypatch, out, "PRM3Full", 0.0, [])
    # a version-1 stage A refuses a version-2 / new rule (as before)
    A = pickle.load(open(out / "stage_a.pkl", "rb"))
    A.pop("version")
    pickle.dump(A, open(out / "stage_a.pkl", "wb"))
    with pytest.raises(ValueError, match="does not match"):
        _stub_action(monkeypatch, out, "AB2Full", 0.0, [])
    assert d["XA"].shape[0] > 0


# ----------------------------------------------------------------------------- row order of the frozen models
def _frozen_npz(env, tmp_path, drop_row=None):
    """label npz in the layout of a5_analyse.CACHE (scene, arm, M, off), rows in a shuffled order, closed-loop scenes off = -1."""
    n = len(env["scene"])
    perm = np.random.default_rng(5).permutation(n)
    off = np.where(np.isin(env["scene"], CLOSED), -1, 1)[perm]
    keep = np.ones(n, bool) if drop_row is None else perm != drop_row          # drop a label row (by its id)
    p = tmp_path / "frozen_labels.npz"
    np.savez(p, scene=env["scene"][perm][keep], arm=env["arm"][perm][keep], M=env["M"][perm][keep], off=off[keep])
    return p, perm[keep]


def test_frozen_order_permutation(dep, tmp_path):
    p, perm = _frozen_npz(dep, tmp_path)
    sc = DP.scene_set("n93c")
    a = DP.load_rows(sc)
    idx = a["idx"]
    order = DP.frozen_order(idx, labels_npz=p)
    assert np.array_equal(np.sort(order), np.arange(len(idx)))
    # the label-row ids of the permuted cache rows follow the file order of the npz restricted to these rows
    rows = np.load(PS.CACHE / "rows.npy")[idx][order]
    expect = [r for r in perm if r in set(np.load(PS.CACHE / "rows.npy")[idx].tolist())]
    assert rows.tolist() == expect
    # the loaded matrices are those rows in that order (rows are then no longer scene-sorted)
    import prm_deploy
    old = prm_deploy.AA.CACHE
    prm_deploy.AA.CACHE = str(p)
    try:
        b = DP.load_rows(sc, order="frozen")
    finally:
        prm_deploy.AA.CACHE = old
    assert np.array_equal(b["XA"], a["XA"][order]) and np.array_equal(b["scene"], a["scene"][order])
    assert np.allclose(b["mb"], a["mb"]) and b["gid"].max() == a["gid"].max()
    assert not (np.diff(b["scene"]) >= 0).all()
    with pytest.raises(ValueError):
        DP.load_rows(sc, order="random")


def test_frozen_order_missing_row_fails(dep, tmp_path):
    a = DP.load_rows(DP.scene_set("n93c"))
    lab = np.load(PS.CACHE / "rows.npy")[a["idx"][0]]
    p, _ = _frozen_npz(dep, tmp_path, drop_row=int(lab))
    with pytest.raises(ValueError, match="does not cover"):
        DP.frozen_order(a["idx"], labels_npz=p)


def test_train_in_frozen_order_records_it_and_differs_from_cache_order_only_by_order(dep, tmp_path, monkeypatch):
    p, _ = _frozen_npz(dep, tmp_path)
    monkeypatch.setattr(DP.AA, "CACHE", str(p))
    a = DP.train("n93c", tmp_path / "ma", tmp_path / "ta.json", order="frozen")
    b = DP.train("n93c", tmp_path / "mb", tmp_path / "tb.json", order="cache")
    assert json.load(open(tmp_path / "ta.json"))["row_order"] == "frozen" and json.load(open(tmp_path / "tb.json"))["row_order"] == "cache"
    # same rows, same targets: thresholds close (a permutation of identical data), models equal up to HGB row-order effects
    for r in DP.RULES_DEPLOY:
        assert np.allclose(a[r], b[r], atol=0.5)
    assert a["_mean_bits"] == pytest.approx(b["_mean_bits"])


# ----------------------------------------------------------------------------- low-memory fit jobs = prm_policy.fit_job
def test_fit_job_equals_prm_policy_fit_job(dep, monkeypatch, tmp_path):
    monkeypatch.setattr(DP, "CHUNK", 37)                                   # many chunks, last one partial
    d = DP.load_rows(DP.scene_set("full"))
    cols = list(PS.ZCOLS)
    PP._T.clear()
    PP._T.update(S=d["S"], AB=d["AB"], G=d["G"], XA=d["XA"], Y=d["Y"], U=d["U"], names=list(DP.ZT), cols=cols,
                 h=DP._halves(d["scene"]), mb=d["mb"], gid=d["gid"])
    X64 = np.c_[d["S"], d["AB"], d["G"]].astype(np.float64)
    zs = []
    for c in (0, 5, 8, 17, 23):                                           # incl. targets with NaN rows and rare classes
        m1, z1 = PP.fit_job(("a", c))
        m2, z2 = DP.fit_job(("a", c))
        assert np.array_equal(z1, z2)
        assert np.array_equal(m1.predict_proba(X64)[:, 1], m2.predict_proba(X64)[:, 1])
    PP._T["Z"] = np.random.default_rng(0).random((len(d["U"]), 24))
    zp = tmp_path / "z.npy"
    np.save(zp, PP._T["Z"])
    DP._B.clear()
    DP._B.update(idx=d["idx"], U=d["U"], gid=d["gid"], mb=d["mb"], zpath=str(zp), cache=None)
    for rule in DP.RULES_DEPLOY:
        g1, r1 = PP.fit_job(("b", rule))
        g2, r2 = DP.fit_job(("b", rule))
        assert r1 == r2
        Xs = PP.design(d["S"], d["AB"], d["G"], PP._T["Z"], rule)
        assert np.array_equal(g1.predict(Xs), g2.predict(Xs))
        assert np.array_equal(DP.design_matrix(rule, d["idx"], PP._T["Z"]), Xs.astype(np.float64))      # chunked float64 design
    DP._B.clear()
