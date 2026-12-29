"""PRM closed-loop rules (predictive-receiver-model.md s5); planning3 arms a5-prm_<rule>-T<thr>-R<rx>-CH<id>[-V<view>]
are dispatched here by chan_sim (rules starting with 'prm_'; arms without -CH are not supported).
  PRM    A5 utility GBDT on [FEAT_S, z-hat]: z-hat = stage-A predicted future receiver information (P(obs_k), P(cov_k),
         P(gain_k), k = 0..6 frames) from [FEAT_S, AB, PRM geometry inputs (pose variant pred)]
  PRMg   A5 utility GBDT on [FEAT_S, PRM geometry inputs]  (direct learned utility, no state model)
  ABPRM  A5 utility GBDT on [FEAT_S, AB, z-hat]
PRM and ABPRM (version 1) were trained on contaminated held / cov / gain targets (predictive-receiver-model.md s9) and
are kept for reproduction only. Version-2 rules (counterfactual targets of prm_cf.py; z-hat = P(obs_k), P(fused coverage
under SKIP), P(G+_k), P(G-_k)):
  PRM2    [FEAT_S, z-hat]          ABPRM2  [FEAT_S, AB, z-hat]
  ABPRMg  [FEAT_S, AB, geometry]   direct learned utility on exactly the stage-A inputs (no state model)
  HYB2    [FEAT_S, AB, geometry, z-hat]
Sender-side inputs only: FEAT_S from the sender view (chan_policy._features), AB online (chan_policy._belief), geometry
from broadcast poses up to t (prm_data.input_row, variant pred) and P(arrive by k) of the TRAINING regime (default: the
models are regime-blind under other regimes; PRM_PARR_CH overrides). The stage-A and stage-B models are trained on the
R0 PAIR5 rows of the 93 row-1 A5 train scenes (train()); stage-B training rows use 2-fold
scene cross-fitted z-hat. Thresholds per rule match RATES as rxb_policy.train. Models: PRM_MODELS (outside git);
thresholds: runs/swarmwm/prm/thresholds.json.
usage: python -I prm_policy.py train      (version 1)
       python -I prm_policy.py train2     (version 2; PRM_OUT = version-2 rows, PRM_MODELS / PRM_THR = version-2 paths)
"""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prm_data as PD  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
MODELS = Path(os.environ.get("PRM_MODELS", "/home/uservutl/work/swarmwm/prm/models"))
THR = Path(os.environ.get("PRM_THR", str(ROOT / "runs/swarmwm/prm/thresholds.json")))
RATES = (0.03, 0.06, 0.09, 0.12, 0.15)
RULES = ("PRM", "PRMg", "ABPRM")
RULES2 = ("PRMg", "ABPRMg", "PRM2", "ABPRM2", "HYB2")
Z_RULES = ("PRM", "ABPRM", "PRM2", "ABPRM2", "HYB2")
RULES_G = ("ABGs", "ABGcv", "ABGo", "ABGu")   # geometry ablation (prm_geom.py): [FEAT_S, AB, static | cv | objt block | forecast std]
RULES_X = ("AB2", "S", "SC") + RULES_G  # AB2: [FEAT_S, AB] direct utility (no geometry, no z); S, SC: sender-only and privileged [FEAT_S, C] rules of prm_align.py (set apx)
SET_SUFFIX = ("Full", "N93", "V2Ap", "V2Bt", "V2", "Ap", "Bt")  # Ap, Bt: label sets of prm_align.py (s10); V2, V2Ap: 639 scenes with the regenerated labels, dU and U_ap; prm_deploy.py model sets: 'ABPRMgFull' = design and model file 'ABPRMg.pkl' of the chunk's PRM_MODELS
TARGETS = ("obs", "cov", "gain")
VARIANT = "pred"
_M = {}


def base_rule(rule):
    """design rule of a rule name; names of the prm_deploy model sets carry a suffix (ABPRMgFull, AB2N93) that only
    separates the arm families of the reports. Every other name is returned unchanged."""
    for s in SET_SUFFIX:
        if rule.endswith(s) and rule[:-len(s)] in RULES2 + RULES_X:
            return rule[:-len(s)]
    return rule


def zcols():
    return [(t, j) for t in TARGETS for j in range(len(PD.K))]


def design(S, AB, G, Z, rule):
    if rule in ("PRM", "PRM2"):
        return np.c_[S, Z]
    if rule == "PRMg":
        return np.c_[S, G]
    if rule in ("ABPRM", "ABPRM2"):
        return np.c_[S, AB, Z]
    if rule == "ABPRMg":
        return np.c_[S, AB, G]
    if rule == "HYB2":
        return np.c_[S, AB, G, Z]
    if rule == "AB2":
        return np.c_[S, AB]
    if rule == "S":
        return np.c_[S]
    if rule == "SC":                         # privileged: G carries the true receiver columns FEAT_C
        return np.c_[S, G]
    if rule in RULES_G:                      # G = the block of the rule (prm_geom.block)
        return np.c_[S, AB, G]
    raise ValueError(rule)


def train():
    import a5_analyse as AA
    import prm_analyse as PA
    import rxb_analyse as RA
    import rxbelief as RB
    D, _ = RA.load()
    Xp, Y, _ = PA.load_prm(D)
    m = D["has"] & ~np.isnan(Xp[:, 0, 0, PD.IN_K.index("p_arr")])
    feats = [str(x) for x in D["feats"]]
    labs = [str(x) for x in D["labs"]]
    nS = feats.index("frames_rem") + 1
    X = np.nan_to_num(D["X"][m].astype(np.float64), nan=0.0, posinf=1e6, neginf=-1e6)
    F = np.nan_to_num(D["F"][m].astype(np.float64), nan=-1.0, posinf=1e6, neginf=-1e6)
    U = D["L"][m][:, labs.index("dU")].astype(np.float64)
    scene, arm, M = D["scene"][m], D["arm"][m], D["M"][m]
    S = X[:, :nS]
    fi = {n: i for i, n in enumerate(RB.FEATS)}
    AB = F[:, [fi[n] for n in RB.F_BELIEF]]
    G = np.nan_to_num(Xp[m][:, PD.VARIANTS.index(VARIANT)].reshape(int(m.sum()), -1), nan=-1.0)
    Ym = Y[m]
    XA = np.c_[S, AB, G]
    MODELS.mkdir(parents=True, exist_ok=True)
    us = np.unique(scene)
    half = set(np.random.default_rng(0).permutation(us)[:len(us) // 2].tolist())
    h = np.array([x in half for x in scene])
    Zcf = np.zeros((len(S), len(zcols())))
    stage_a = {}
    for c, (t, j) in enumerate(zcols()):
        y = Ym[:, j, PD.TARGETS.index(t)]
        ok = ~np.isnan(y)
        stage_a[(t, j)] = PA.hgb_clf().fit(XA[ok], y[ok].astype(int))
        for a_, b_ in ((h, ~h), (~h, h)):
            if not b_.any():
                continue
            if len(np.unique(y[a_ & ok])) < 2:       # degenerate half (smoke runs with < 2 scenes only)
                Zcf[b_, c] = stage_a[(t, j)].predict_proba(XA[b_])[:, 1]
                continue
            mm = PA.hgb_clf().fit(XA[a_ & ok], y[a_ & ok].astype(int))
            Zcf[b_, c] = mm.predict_proba(XA[b_])[:, 1]
        print(f"stage A {t}@{PD.K[j]} n={int(ok.sum())}", flush=True)
    pickle.dump(dict(cols=zcols(), models=stage_a, variant=VARIANT, nS=nS, n_ab=AB.shape[1], n_g=G.shape[1], train_ch=PD.CH),
                open(MODELS / "stage_a.pkl", "wb"))
    gid = AA.groups_of(dict(scene=scene, arm=arm, M=M))
    mb = float(M[:, 4].astype(float).mean())
    thr = {"_mean_bits": mb}
    for rule in RULES:
        Xs = design(S, AB, G, Zcf, rule)
        g = PA.hgb_reg().fit(Xs, U)
        pickle.dump(dict(rule=rule, model=g), open(MODELS / f"{rule}.pkl", "wb"))
        s = g.predict(Xs)
        smax = np.full(gid.max() + 1, -np.inf)
        np.maximum.at(smax, gid, s)
        row = []
        for rate in RATES:
            q = min(rate * 1000 * 0.5 / mb, 1.0)
            row.append(float(np.quantile(smax, 1 - q)) if q < 1 else float(smax.min() - 1))
        thr[rule] = row
        print(rule, row, flush=True)
    THR.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(design="predictive-receiver-model.md s5", rates_kbit_s=RATES, thresholds=thr, n_rows=int(len(S)),
                   n_scenes=int(len(us))), open(THR, "w"), indent=1)


class Const:
    """stand-in classifier for a training part with a single class (G- is rare)."""

    def __init__(self, p):
        self.p = float(p)

    def predict_proba(self, X):
        return np.tile([1.0 - self.p, self.p], (len(X), 1))


def fit_clf(X, y):
    import prm_analyse as PA
    return Const(y.mean() if len(y) else 0.0) if len(np.unique(y)) < 2 else PA.hgb_clf().fit(X, y)


def fit_job(a):
    """version-2 worker (fork; arrays in _T): ('a', c) -> (stage-A model of column c, 2-fold cross-fitted z);
    ('b', rule) -> (stage-B model, thresholds)."""
    import prm_analyse as PA
    kind, x = a
    if kind == "a":
        t, j = _T["cols"][x]
        y = _T["Y"][:, j, _T["names"].index(t)]
        ok, XA, h = ~np.isnan(y), _T["XA"], _T["h"]
        z = np.zeros(len(y))
        for a_, b_ in ((h, ~h), (~h, h)):
            z[b_] = fit_clf(XA[a_ & ok], y[a_ & ok].astype(int)).predict_proba(XA[b_])[:, 1]
        return fit_clf(XA[ok], y[ok].astype(int)), z
    Xs = design(_T["S"], _T["AB"], _T["G"], _T.get("Z"), x)
    g = PA.hgb_reg().fit(Xs, _T["U"])
    s, gid = g.predict(Xs), _T["gid"]
    smax = np.full(gid.max() + 1, -np.inf)
    np.maximum.at(smax, gid, s)
    row = []
    for rate in RATES:
        q = min(rate * 1000 * 0.5 / _T["mb"], 1.0)
        row.append(float(np.quantile(smax, 1 - q)) if q < 1 else float(smax.min() - 1))
    return g, row


_T = {}


def train2():
    """version-2 deployment models: identical estimator, rows and thresholds rule as train(); counterfactual targets."""
    import a5_analyse as AA
    import prm_analyse2 as P2A
    import prm_cf as PC
    d = P2A.build()
    us = np.unique(d["scene"])
    half = set(np.random.default_rng(0).permutation(us)[:len(us) // 2].tolist())
    cols = [(t, j) for t in P2A.ZT for j in range(len(PD.K))]
    S, AB, G = (d[k].astype(np.float64) for k in ("S", "AB", "G"))
    _T.update(S=S, AB=AB, G=G, XA=np.c_[S, AB, G], Y=d["Y"], U=d["U"], names=PC.TARGETS, cols=cols,
              h=np.array([x in half for x in d["scene"]]), mb=float(d["M"][:, 4].astype(float).mean()),
              gid=AA.groups_of(dict(scene=d["scene"], arm=d["arm"], M=d["M"])))
    MODELS.mkdir(parents=True, exist_ok=True)
    P2A._G.clear()
    ra = P2A.pmap(fit_job, [("a", c) for c in range(len(cols))])
    pickle.dump(dict(cols=cols, models={c: m for c, (m, _) in zip(cols, ra)}, variant=VARIANT, nS=S.shape[1],
                     n_ab=AB.shape[1], n_g=G.shape[1], train_ch="R0", version=PC.VERSION), open(MODELS / "stage_a.pkl", "wb"))
    _T["Z"] = np.column_stack([z for _, z in ra])
    thr = {"_mean_bits": _T["mb"]}
    for rule, (g, row) in zip(RULES2, P2A.pmap(fit_job, [("b", r) for r in RULES2])):
        pickle.dump(dict(rule=rule, model=g, version=PC.VERSION), open(MODELS / f"{rule}.pkl", "wb"))
        thr[rule] = row
        print(rule, row, flush=True)
    THR.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(design="predictive-receiver-model.md s9", version=PC.VERSION, rates_kbit_s=RATES, thresholds=thr,
                   n_rows=int(len(S)), n_scenes=int(len(us))), open(THR, "w"), indent=1)


def _load(rule):
    rule = base_rule(rule)
    if "A" not in _M:
        _M["A"] = pickle.load(open(MODELS / "stage_a.pkl", "rb"))
    if (_M["A"].get("version", 1) >= 2) != (rule in RULES2 + RULES_X) and rule != "PRMg":
        raise ValueError(f"rule {rule} does not match the stage-A model version in {MODELS}")
    if rule not in _M:
        _M[rule] = pickle.load(open(MODELS / f"{rule}.pkl", "rb"))["model"]
    return _M["A"], _M[rule]


def action(scene, fc, vtab, vinfl, vlog, r, f, rule, thr, seed, reg):
    import chan_policy as CP
    import rxb_policy as RP
    rule = base_rule(rule)
    if rule not in RULES + RULES2 + RULES_X:
        raise ValueError(f"unknown PRM rule {rule}")
    cands = fc.cands[0]
    if not cands:
        return None
    A, g = _load(rule)
    S, C = CP._features(scene, fc, vtab, vinfl, vlog, r, f)
    if rule in ("S", "SC"):
        sc = g.predict(design(S, None, C, None, rule))
        k = int(np.argmax(sc))
        return cands[k] if sc[k] > thr else None
    AB = CP._belief(scene, fc, vlog, r, f, seed, reg, "online")[:, CP.B_COLS]
    poses = RP._poses(scene.name)
    interval = float(np.median(np.diff(scene.T[:f + 1]))) if f else 0.5
    vi = PD.VARIANTS.index(A["variant"])
    pch = os.environ.get("PRM_PARR_CH", A.get("train_ch", "R0"))   # regime of the p_arr input (default: training)
    if rule in RULES_G:
        import prm_geom
        G = np.concatenate([prm_geom.serve(scene, poses, int(m[0][0]), int(m[0][1]), r, f, interval, rule, A["variant"]) for m in cands])
    else:
        G = None if rule in RULES_X else np.array([np.nan_to_num(PD.input_row(scene, poses, int(m[0][0]), int(m[0][1]), r, f, pch,
                                                                              interval)[vi].ravel(), nan=-1.0) for m in cands])
    Z = None
    if rule in Z_RULES:
        XA = np.c_[S, AB, G]
        Z = np.column_stack([A["models"][c].predict_proba(XA)[:, 1] for c in A["cols"]])
    sc = g.predict(design(S, AB, G, Z, rule))
    k = int(np.argmax(sc))
    return cands[k] if sc[k] > thr else None


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train()
    elif sys.argv[1] == "train2":
        train2()
