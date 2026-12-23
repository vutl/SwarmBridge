"""PRM offline analysis (predictive-receiver-model.md s4-s5). Joins prm_data rows (PRM_OUT/prm_<scene>.npz) to the A5
label cache and the rxbelief features (rxb_analyse.load), on the same row keys (scene, source arm, decision, candidate).

Stage A (state model): per target in PRM_TARGETS (default obs, cov, gain) and horizon k, a HistGradientBoosting
classifier on [FEAT_S, AB, PRM geometry inputs of the pose variant] over the rows whose target is defined (real
objects present at t + k). Out-of-fold predictions over the A5 offset folds (AA.FOLDS); for the training side of
stage B, predictions are cross-fitted on 2 inner scene halves of the training folds (as rxb_analyse S+LB).
Stage B (decision): the A5 GBDT on dU with the arms
  S, S+GEO, S+AB, S+LB, S+PRMg (geometry inputs only = direct learned utility), S+PRM (predicted z), S+AB+PRM,
  diagnostics S+C, S+Z (true future z), S+C+Z;
and for every further pose variant in PRM_VARIANTS (default pred only): S+PRMg:<v>, S+PRM:<v>.
Metrics: prediction AUC / Brier / log loss per target and k vs the geometry-only logistic on d_r and the base rate
(scene-cluster bootstrap of the AUC difference), AB pv for held at k = 0; decision utility at matched send fractions,
dS = U(arm) - U(S) and rec = (U(arm) - U(S)) / (U(S+C) - U(S)) with scene-cluster bootstrap (rxb_analyse functions).
Output runs/swarmwm/prm/offline_<ch>.json.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a5_analyse as AA  # noqa: E402
import prm_data as PD  # noqa: E402
import rxb_analyse as RA  # noqa: E402
import rxbelief as RB  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
CH = os.environ.get("PRM_CH", "R0")
TARGETS = os.environ.get("PRM_TARGETS", "obs,cov,gain").split(",")
VARIANTS = os.environ.get("PRM_VARIANTS", "pred").split(",")
NBA = int(os.environ.get("PRM_NBOOT_AUC", "200"))
QS = RA.QS


def hgb_clf():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)


def hgb_reg():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)


def load_prm(D):
    """PRM inputs X (n, V, K, IN) and targets Y (n, K, T) aligned to the label rows D (NaN where missing)."""
    n = len(D["L"])
    idx = {(int(s), int(a), int(di), int(ci)): i for i, (s, a, di, ci) in
           enumerate(zip(D["scene"], D["arm"], D["M"][:, 0], D["M"][:, 3]))}
    X = np.full((n, len(PD.VARIANTS), len(PD.K), len(PD.IN_K)), np.nan, np.float32)
    Y = np.full((n, len(PD.K), len(PD.TARGETS)), np.nan, np.float32)
    meta = np.full((n, 2), -9, np.int32)
    suf = "" if CH == "R0" else f"_{CH}"
    hit = 0
    for p in sorted(Path(PD.OUT).glob(f"prm_scene_*{suf}.npz")):
        if CH == "R0" and p.stem.count("_") > 2:
            continue
        z = np.load(p)
        sc = int(z["scene"])
        for row, (ai, di, ci, r, f, gid, arr) in enumerate(z["meta"]):
            i = idx.get((sc, int(ai), int(di), int(ci)))
            if i is not None:
                X[i], Y[i], meta[i] = z["X"][row], z["Y"][row], (gid, arr)
                hit += 1
    print(f"PRM rows joined {hit} / {n}", flush=True)
    return X, Y, meta


def auc_ci(y, s, scene, nb=NBA, seed=0):
    from sklearn.metrics import roc_auc_score
    scs = np.unique(scene)
    pos = {x: np.nonzero(scene == x)[0] for x in scs}
    g = np.random.default_rng(seed)
    out = []
    for _ in range(nb):
        ii = np.concatenate([pos[x] for x in g.choice(scs, len(scs))])
        if 0 < y[ii].mean() < 1:
            out.append(roc_auc_score(y[ii], s[ii]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def auc_diff_ci(y, s1, s2, scene, nb=NBA, seed=0):
    from sklearn.metrics import roc_auc_score
    scs = np.unique(scene)
    pos = {x: np.nonzero(scene == x)[0] for x in scs}
    g = np.random.default_rng(seed)
    out = []
    for _ in range(nb):
        ii = np.concatenate([pos[x] for x in g.choice(scs, len(scs))])
        if 0 < y[ii].mean() < 1:
            out.append(roc_auc_score(y[ii], s1[ii]) - roc_auc_score(y[ii], s2[ii]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def stage_a(XA, Y, scene, off, mask_rows):
    """returns (oof (n, nt*nk), train-side cross-fit per outer fold {fi: (rows, preds)}) for targets x horizons."""
    cols = [(t, k) for t in TARGETS for k in range(len(PD.K))]
    oof = np.full((len(XA), len(cols)), np.nan)
    inner = {fi: np.full((int((~np.isin(off, fold)).sum()), len(cols)), np.nan) for fi, fold in enumerate(AA.FOLDS)}
    for c, (t, k) in enumerate(cols):
        y = Y[:, k, PD.TARGETS.index(t)]
        ok = ~np.isnan(y) & mask_rows
        for fi, fold in enumerate(AA.FOLDS):
            te = np.isin(off, fold)
            tr = ~te
            m = hgb_clf().fit(XA[tr & ok], y[tr & ok].astype(int))
            oof[te, c] = m.predict_proba(XA[te])[:, 1]
            trs = np.nonzero(tr)[0]
            sc_tr = np.unique(scene[trs])
            half = set(np.random.default_rng(fi).permutation(sc_tr)[:len(sc_tr) // 2].tolist())
            h = np.array([x in half for x in scene[trs]])
            for a_, b_ in ((h, ~h), (~h, h)):
                fit_rows = trs[a_ & ok[trs]]
                mm = hgb_clf().fit(XA[fit_rows], y[fit_rows].astype(int))
                inner[fi][b_, c] = mm.predict_proba(XA[trs[b_]])[:, 1]
        print(f"stage A {t} k={PD.K[k]} done", flush=True)
    return cols, oof, inner


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    D, _ = RA.load()
    Xp, Y, pmeta = load_prm(D)
    m = D["has"] & ~np.isnan(Xp[:, 0, 0, PD.IN_K.index("p_arr")])
    print(f"rows with labels + belief + PRM: {int(m.sum())}", flush=True)
    feats = [str(x) for x in D["feats"]]
    labs = [str(x) for x in D["labs"]]
    nS = feats.index("frames_rem") + 1
    iC = [feats.index(c) for c in RA.AA_FEAT_C()]
    X = np.nan_to_num(D["X"][m].astype(np.float64), nan=0.0, posinf=1e6, neginf=-1e6)
    F = np.nan_to_num(D["F"][m].astype(np.float64), nan=-1.0, posinf=1e6, neginf=-1e6)
    U = D["L"][m][:, labs.index("dU")].astype(np.float64)
    scene, arm, off, M = D["scene"][m], D["arm"][m], D["off"][m], D["M"][m]
    Xp, Y = Xp[m], Y[m]
    gid = AA.groups_of(dict(scene=scene, arm=arm, M=M))
    S, Cb = X[:, :nS], X[:, iC]
    fi = {n: i for i, n in enumerate(RB.FEATS)}
    AB = F[:, [fi[n] for n in RB.F_BELIEF]]
    GEO = F[:, [fi[n] for n in RB.F_GEO]]
    tsel = [PD.TARGETS.index(t) for t in ("obs", "own", "held", "cov", "gain")]
    Z = np.nan_to_num(Y[:, :, tsel].reshape(len(Y), -1), nan=-1.0)
    sets = {"S": S, "S+GEO": np.c_[S, GEO], "S+AB": np.c_[S, AB], "S+C": np.c_[S, Cb], "S+Z": np.c_[S, Z],
            "S+C+Z": np.c_[S, Cb, Z]}
    cross = {}                                   # arm -> (test-side matrix, {fi: train-side matrix})
    # static C-hat (as rxb_analyse S+LB)
    XAB = np.c_[S, AB]
    Chat = np.zeros_like(Cb)
    for fold in AA.FOLDS:
        te = np.isin(off, fold)
        Chat[te] = AA.mlp_fit_predict(XAB[~te], Cb[~te], XAB[te], groups=scene[~te])
    ch_in = {}
    for fi_, fold in enumerate(AA.FOLDS):
        te = np.isin(off, fold)
        trs = np.nonzero(~te)[0]
        sc_tr = np.unique(scene[trs])
        half = set(np.random.default_rng(fi_).permutation(sc_tr)[:len(sc_tr) // 2].tolist())
        h = np.array([x in half for x in scene[trs]])
        o = np.zeros((len(trs), Cb.shape[1]))
        for a_, b_ in ((h, ~h), (~h, h)):
            o[b_] = AA.mlp_fit_predict(XAB[trs][a_], Cb[trs][a_], XAB[trs][b_], groups=scene[trs][a_])
        ch_in[fi_] = o
    cross["S+LB"] = (np.c_[S, Chat], {k: np.c_[S[~np.isin(off, AA.FOLDS[k])], v] for k, v in ch_in.items()})
    pred_metrics = {}
    for v in VARIANTS:
        vi = PD.VARIANTS.index(v)
        G = np.nan_to_num(Xp[:, vi].reshape(len(Xp), -1), nan=-1.0)
        tag = "" if v == "pred" else f":{v}"
        sets[f"S+PRMg{tag}"] = np.c_[S, G]
        XA = np.c_[S, AB, G]
        cols, oof, inner = stage_a(XA, Y, scene, off, np.ones(len(XA), bool))
        cross[f"S+PRM{tag}"] = (np.c_[S, oof], {k: np.c_[S[~np.isin(off, AA.FOLDS[k])], inner[k]] for k in inner})
        if v == "pred":
            cross["S+AB+PRM"] = (np.c_[S, AB, oof],
                                 {k: np.c_[S[~np.isin(off, AA.FOLDS[k])], AB[~np.isin(off, AA.FOLDS[k])], inner[k]]
                                  for k in inner})
        # prediction metrics (outer OOF) vs geometry-only logistic on d_r and the base rate
        pm = {}
        for c, (t, k) in enumerate(cols):
            y = Y[:, k, PD.TARGETS.index(t)]
            ok = ~np.isnan(y)
            yy = y[ok].astype(int)
            if not 0 < yy.mean() < 1:
                continue
            d = np.nan_to_num(Xp[:, vi, k, PD.IN_K.index("d_r")], nan=999.0)
            geo = np.zeros(len(y))
            for fold in AA.FOLDS:
                te = np.isin(off, fold)
                lr = LogisticRegression().fit(np.c_[np.log1p(d[~te & ok])], y[~te & ok].astype(int))
                geo[te] = lr.predict_proba(np.c_[np.log1p(d[te])])[:, 1]
            base = np.zeros(len(y))
            for fold in AA.FOLDS:
                te = np.isin(off, fold)
                base[te] = y[~te & ok].mean()
            p = np.clip(oof[ok, c], 1e-6, 1 - 1e-6)
            rec = dict(n=int(ok.sum()), rate=float(yy.mean()), auc=float(roc_auc_score(yy, p)),
                       auc_ci=auc_ci(yy, p, scene[ok]), auc_geo=float(roc_auc_score(yy, geo[ok])),
                       auc_diff_ci=auc_diff_ci(yy, p, geo[ok], scene[ok]),
                       brier=float(brier_score_loss(yy, p)), brier_geo=float(brier_score_loss(yy, geo[ok])),
                       brier_base=float(brier_score_loss(yy, base[ok])), logloss=float(log_loss(yy, p)),
                       logloss_geo=float(log_loss(yy, np.clip(geo[ok], 1e-6, 1 - 1e-6))))
            if t in ("cov",) and PD.K[k] == 0:
                rec["auc_ab_pv"] = float(roc_auc_score(yy, F[ok, fi["ab_pv"]]))
            pm[f"{t}@{PD.K[k]}"] = rec
            print(f"[{v}] {t}@{PD.K[k]} n={rec['n']} rate={rec['rate']:.3f} AUC {rec['auc']:.3f} "
                  f"(geo {rec['auc_geo']:.3f}) Brier {rec['brier']:.4f} (geo {rec['brier_geo']:.4f}, "
                  f"base {rec['brier_base']:.4f})", flush=True)
        pred_metrics[v] = pm
    # stage B
    oof_u, thr_res = {}, {}
    names = list(sets) + list(cross)
    for name in names:
        pred = np.zeros(len(U))
        des = []
        for fi_, fold in enumerate(AA.FOLDS):
            te = np.isin(off, fold)
            tr = ~te
            if name in cross:
                Xte, Xtr = cross[name][0][te], cross[name][1][fi_]
            else:
                Xte, Xtr = sets[name][te], sets[name][tr]
            g = hgb_reg().fit(Xtr, U[tr])
            pred[te] = g.predict(Xte)
            thr = AA.fit_thr(g.predict(Xtr), U[tr], gid[tr])
            des.append(AA.decision_eval(pred[te], U[te], gid[te], thr)[0])
        oof_u[name] = pred
        thr_res[name] = {k: float(np.mean([d[k] for d in des])) for k in des[0]}
        print(f"{name}: U/dec at thr {thr_res[name]['U_sum_per_dec']:.4f} send {thr_res[name]['send_rate']:.3f}",
              flush=True)
    curves = {n: RA.per_scene_curve(p, U, gid, scene, QS) for n, p in oof_u.items()}
    curves["oracle"] = RA.per_scene_curve(U, U, gid, scene, QS)
    base_num, den = curves["S"]
    c_num, _ = curves["S+C"]
    res = {}
    for n, (num, _) in curves.items():
        e, lo, hi = RA.cluster_boot((num, den))
        d, dlo, dhi = RA.cluster_boot((num - base_num, den))
        g = np.random.default_rng(1)
        rec = (num.sum(0) - base_num.sum(0)) / np.maximum(c_num.sum(0) - base_num.sum(0), 1e-12)
        rb = []
        for _ in range(RA.NB):
            i = g.integers(0, len(den), len(den))
            rb.append((num[i].sum(0) - base_num[i].sum(0)) / np.maximum(c_num[i].sum(0) - base_num[i].sum(0), 1e-12))
        rb = np.asarray(rb)
        res[n] = {str(q): dict(U=float(e[j]), U_lo=float(lo[j]), U_hi=float(hi[j]), dS=float(d[j]),
                               dS_lo=float(dlo[j]), dS_hi=float(dhi[j]), rec=float(rec[j]),
                               rec_lo=float(np.percentile(rb[:, j], 2.5)), rec_hi=float(np.percentile(rb[:, j], 97.5)))
                  for j, q in enumerate(QS)}
    # pairwise contrasts that isolate the state model
    pairs = [("S+PRM", "S+PRMg"), ("S+PRM", "S+GEO"), ("S+PRM", "S+AB"), ("S+AB+PRM", "S+AB"), ("S+PRM", "S+LB")]
    contr = {}
    for a, b in pairs:
        if a in curves and b in curves:
            d, dlo, dhi = RA.cluster_boot((curves[a][0] - curves[b][0], den))
            contr[f"{a} - {b}"] = {str(q): [float(d[j]), float(dlo[j]), float(dhi[j])] for j, q in enumerate(QS)}
    out = dict(ch=CH, n_rows=int(len(U)), n_dec=int(len(np.unique(gid))), n_scenes=int(len(np.unique(scene))), qs=QS,
               K=list(PD.K), targets=TARGETS, variants=VARIANTS, prediction=pred_metrics, curves=res, contrasts=contr,
               at_thr=thr_res, note="offline; U = dTP - dFP over the scene remainder (PAIR5, R0); OOF over A5 offset "
                                     "folds; stage-A predictions cross-fitted; S+Z / S+C are privileged diagnostics")
    outj = ROOT / f"runs/swarmwm/prm/offline_{CH}.json"
    outj.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outj, "w"), indent=1)
    print(json.dumps({n: {q: (round(v["dS"], 4), round(v["rec"], 3)) for q, v in r.items()} for n, r in res.items()},
                     indent=0), flush=True)
    print(json.dumps(contr, indent=0), flush=True)


if __name__ == "__main__":
    main()
