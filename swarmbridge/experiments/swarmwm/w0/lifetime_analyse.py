"""Analyse lifetime.py outputs (train scenes; GT only for labels and scoring).

usage: lifetime_analyse.py drift <drift_dir> <out.json> [--fit <validity_model.json>]
       lifetime_analyse.py pair <pair_dir> <out.json> [--arm greedy-objt-L0] [--validity <model.json>]

drift: validity P(err <= 2 m) and calibration of the receiver's variance growth by age / speed / existence;
       fits a scene-grouped logistic validity model u(features) and a calibrated variance growth.
pair:  realised effect of each candidate vs SKIP over the rest of the scene (exact pooled AP difference; fixed
       operating-point TP / FP / G4 counts; GOSPA parts), against the decision-time objective predictions.
"""
import argparse
import glob
import gzip
import json
import math
import os
import pickle
from pathlib import Path

import numpy as np

MATCH = 2.0          # evaluation match radius (coverage2.greedy_eval)


# ----------------------------------------------------------------------------- shared
def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return None
    ra = np.argsort(np.argsort(a[ok]))
    rb = np.argsort(np.argsort(b[ok]))
    return float(np.corrcoef(ra, rb)[0, 1])


def auc(score, y):
    score, y = np.asarray(score, float), np.asarray(y, bool)
    ok = np.isfinite(score)
    score, y = score[ok], y[ok]
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return None
    r = np.argsort(np.argsort(score)) + 1.0
    # average ranks for ties
    order = np.argsort(score)
    s_sorted = score[order]
    ranks = np.empty(len(score))
    i = 0
    while i < len(score):
        j = i
        while j + 1 < len(score) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ----------------------------------------------------------------------------- drift
FEATS = ["age", "age2", "speed", "speed_age", "log_std0", "logit_r", "since_det", "det_now", "log_hits"]


def feat_matrix(age, speed, std0, r, since_det, det_now, hits):
    r = np.clip(r, 1e-4, 1 - 1e-4)
    return np.c_[age, age ** 2, speed, speed * age, np.log(std0 + 1e-3), np.log(r / (1 - r)), since_det, det_now,
                 np.log1p(hits)]


def fit_logreg(X, y, l2=1e-3, iters=50):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    w = np.zeros(Z.shape[1])
    for _ in range(iters):                       # Newton / IRLS
        p = 1 / (1 + np.exp(-Z @ w))
        g = Z.T @ (p - y) + l2 * np.r_[0, w[1:]]
        H = (Z * (p * (1 - p))[:, None]).T @ Z + l2 * np.diag(np.r_[0, np.ones(len(w) - 1)])
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return dict(mu=mu.tolist(), sd=sd.tolist(), intercept=float(w[0]), coef=w[1:].tolist(), feats=FEATS)


def predict_logreg(m, X):
    z = ((X - np.array(m["mu"])) / np.array(m["sd"])) @ np.array(m["coef"]) + m["intercept"]
    return 1 / (1 + np.exp(-z))


def load_drift(d):
    rows, scene = [], []
    for k, fn in enumerate(sorted(glob.glob(os.path.join(d, "drift_*.npz")))):
        z = np.load(fn)
        rows.append(z["rows"])
        scene.append(np.full(len(z["rows"]), k))
        cols = list(z["cols"])
    return np.concatenate(rows), np.concatenate(scene), cols


def drift(args):
    R, scene, cols = load_drift(args.dir)
    c = {k: i for i, k in enumerate(cols)}
    age, err, near = R[:, c["age"]], R[:, c["err"]], R[:, c["near_any"]]
    gid = R[:, c["gid"]]
    y = err <= MATCH
    out = dict(n_rows=int(len(R)), n_scenes=int(scene.max() + 1), match_radius=MATCH,
               frac_false_at_send=float((gid < 0).mean()))
    # validity by age bin, overall and by speed / existence / detection status
    ab = [0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.01]
    def by_age(mask):
        res = []
        for lo, hi in zip(ab[:-1], ab[1:]):
            m = mask & (age >= lo) & (age < hi)
            if m.sum() < 30:
                res.append(None)
                continue
            res.append(dict(age=[lo, hi], n=int(m.sum()), valid=float(y[m].mean()),
                            near_any_le2=float((near[m] <= MATCH).mean()), far_gt4=float((near[m] > 4.0).mean()),
                            median_err=float(np.median(err[m][np.isfinite(err[m])])) if np.isfinite(err[m]).any() else None))
        return res
    out["by_age"] = by_age(np.ones(len(R), bool))
    sp = R[:, c["speed"]]
    out["by_age_speed"] = {f"{lo}-{hi}": by_age((sp >= lo) & (sp < hi)) for lo, hi in ((0, 1), (1, 5), (5, 10), (10, 99))}
    r = R[:, c["r"]]
    out["by_age_r"] = {f"{lo}-{hi}": by_age((r >= lo) & (r < hi)) for lo, hi in ((0, .5), (.5, .8), (.8, .95), (.95, 1.01))}
    out["by_age_det_now"] = {str(k): by_age(R[:, c["det_now"]] == k) for k in (0, 1)}
    # calibration of the receiver's variance growth: normalised squared error per axis (1 = calibrated)
    ok = np.isfinite(err) & (err < 20)
    nse = 0.5 * (R[:, c["ex"]] ** 2 / R[:, c["vx_pred"]] + R[:, c["ey"]] ** 2 / R[:, c["vy_pred"]])
    out["nse_by_age"] = []
    for lo, hi in zip(ab[:-1], ab[1:]):
        m = ok & (age >= lo) & (age < hi)
        if m.sum() < 30:
            continue
        out["nse_by_age"].append(dict(age=[lo, hi], n=int(m.sum()), median_nse=float(np.median(nse[m])),
                                      mean_nse_trim=float(np.mean(np.minimum(nse[m], 50))),
                                      p_chi2_99=float((2 * nse[m] <= 9.21).mean())))
    # empirical variance growth: per-axis squared error vs age (rows valid at send, err < 20), robust per bin
    std0 = R[:, c["std0"]]
    X = feat_matrix(age, sp, std0, r, R[:, c["since_det"]], R[:, c["det_now"]], R[:, c["hits"]])
    # scene-grouped 4-fold CV for the validity model
    folds = scene % 4
    pred = np.zeros(len(R))
    for k in range(4):
        tr, te = folds != k, folds == k
        m = fit_logreg(X[tr], y[tr].astype(float))
        pred[te] = predict_logreg(m, X[te])
    out["validity_cv"] = dict(auc=auc(pred, y), brier=float(np.mean((pred - y) ** 2)),
                              brier_age_only=None, prevalence=float(y.mean()))
    # age-only reference (same CV)
    pa = np.zeros(len(R))
    for k in range(4):
        tr, te = folds != k, folds == k
        m = fit_logreg(X[tr][:, :2], y[tr].astype(float))
        m["feats"] = FEATS[:2]
        pa[te] = 1 / (1 + np.exp(-(((X[te][:, :2] - np.array(m["mu"])) / np.array(m["sd"])) @ np.array(m["coef"]) + m["intercept"])))
    out["validity_cv"]["auc_age_only"] = auc(pa, y)
    out["validity_cv"]["brier_age_only"] = float(np.mean((pa - y) ** 2))
    cal = []
    for lo in np.arange(0, 1, 0.1):
        m = (pred >= lo) & (pred < lo + 0.1)
        if m.sum() >= 50:
            cal.append([float(lo), int(m.sum()), float(pred[m].mean()), float(y[m].mean())])
    out["validity_cv"]["calibration"] = cal
    full = fit_logreg(X, y.astype(float))
    out["validity_model"] = full
    # receiver-observable variants: packet content only (age, speed, std0), and + existence metadata r
    subsets = {"rx": [0, 1, 2, 3, 4], "rx_meta": [0, 1, 2, 3, 4, 5]}
    models = {"full": full}
    for nm, cols_ in subsets.items():
        pv = np.zeros(len(R))
        for k in range(4):
            tr, te = folds != k, folds == k
            m = fit_logreg(X[tr][:, cols_], y[tr].astype(float))
            pv[te] = predict_logreg(m, X[te][:, cols_])
        m = fit_logreg(X[:, cols_], y.astype(float))
        m["feats"] = [FEATS[i] for i in cols_]
        m["cols"] = cols_
        models[nm] = m
        out["validity_cv"][f"auc_{nm}"] = auc(pv, y)
        out["validity_cv"][f"brier_{nm}"] = float(np.mean((pv - y) ** 2))
    models["full"]["cols"] = list(range(len(FEATS)))
    if args.fit:
        json.dump(models, open(args.fit, "w"), indent=1)
    json.dump(out, open(args.out, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("n_rows", "n_scenes", "frac_false_at_send", "validity_cv")}, indent=1))
    for b in out["by_age"]:
        if b:
            print(f"age {b['age']} n={b['n']} valid={b['valid']:.3f} near<=2={b['near_any_le2']:.3f} far>4={b['far_gt4']:.3f} med_err={b['median_err']}")
    for b in out["nse_by_age"]:
        print(f"nse age {b['age']} median {b['median_nse']:.2f} trim-mean {b['mean_nse_trim']:.2f} within chi2_99 {b['p_chi2_99']:.3f}")


# ----------------------------------------------------------------------------- pair
def ap_from(scores, tps, n_all):
    order = np.argsort(-scores, kind="stable")
    tp = tps[order]
    ctp = np.cumsum(tp)
    prec = ctp / np.arange(1, len(tp) + 1)
    rec = ctp / max(n_all, 1)
    return float(np.sum(np.diff(np.r_[0, rec]) * np.maximum.accumulate(prec[::-1])[::-1]))


def pair(args):
    files = sorted(glob.glob(os.path.join(args.dir, f"pair_{args.arm}_*.pkl.gz")))
    D = [pickle.load(gzip.open(fn, "rb")) for fn in files]
    V3 = []                                        # PAIR3 v3-objective predictions, keyed (rx, f, cand, obj code)
    for fn, d in zip(files, D):
        f3 = fn.replace(f"pair_{args.arm}_", f"pair3_{args.arm}_")
        V3.append(pickle.load(gzip.open(f3, "rb")) if os.path.exists(f3) else {})
    # base pool
    keys, base = [], []
    n_all = 0
    for si, d in enumerate(D):
        for (rx, f), (rows, parts) in d["base_rows"].items():
            keys.append((si, rx, f))
            base.append(rows)
            n_all += d.get("n_gt", {}).get((rx, f), parts[0])
    idx = {k: i for i, k in enumerate(keys)}
    lens = np.array([len(b) for b in base])
    start = np.r_[0, np.cumsum(lens)[:-1]]
    pool = np.concatenate(base)
    S0, TP0 = pool[:, 0], pool[:, 1]
    ap0 = ap_from(S0, TP0, n_all)
    # fixed operating point: score threshold where pooled base precision first drops below p_target
    order = np.argsort(-S0, kind="stable")
    prec = np.cumsum(TP0[order]) / np.arange(1, len(order) + 1)
    p_target = float(args.p_target) if args.p_target else float(TP0.mean())
    okp = np.where(prec >= p_target)[0]
    thr = S0[order][okp.max()] if len(okp) else np.inf

    def realised(si, rx, f, rows_list):
        """pooled AP and threshold counts when frames >= f of (si, rx) are replaced by rows_list."""
        drop = np.zeros(len(pool), bool)
        for f2 in range(f, f + len(rows_list)):
            i = idx[(si, rx, f2)]
            drop[start[i]:start[i] + lens[i]] = True
        new = np.concatenate([r for r in rows_list]) if rows_list else np.empty((0, 4))
        sc = np.r_[S0[~drop], new[:, 0]]
        tp = np.r_[TP0[~drop], new[:, 1]]
        a = ap_from(sc, tp, n_all)
        above = new[:, 0] >= thr
        return a, dict(tp=float((new[above, 1] == 1).sum()), fp=float((new[above, 1] == 0).sum()),
                       g4=float(((new[above, 1] == 1) & (new[above, 2] == 4)).sum()))

    recs = []
    for si, d in enumerate(D):
        for dec in d["decisions"]:
            rx, f = dec["rx"], dec["f"]
            cd = dec["cands"]
            if None not in cd:
                continue
            ap_skip, cnt_skip = realised(si, rx, f, cd[None]["rows"])
            parts_skip = np.array(cd[None]["parts"], float)
            for c, v in cd.items():
                if c is None:
                    continue
                ap_c, cnt_c = realised(si, rx, f, v["rows"])
                parts_c = np.array(v["parts"], float)
                dp = (parts_c - parts_skip).sum(0)             # n, missed, false, loc, false_near
                tr = np.array(v["trace"], float).reshape(-1, 4)
                pr = dict(v["pred"] or {})
                for (r3, f3_, c3, oc), val in V3[si].items():
                    if r3 == rx and f3_ == f and c3 == c:
                        pr[f"v3_{oc}"] = val
                recs.append(dict(si=si, rx=rx, f=f, cand=list(c), executed=int(c == dec["executed"]),
                                 in_short=int(c in dec["shortlist"]), gid=v["gid"],
                                 dAP=ap_c - ap_skip, dTP=cnt_c["tp"] - cnt_skip["tp"], dFP=cnt_c["fp"] - cnt_skip["fp"],
                                 dG4=cnt_c["g4"] - cnt_skip["g4"], dMissed=dp[1], dFalse=dp[2], dFalseNear=dp[4],
                                 dFalseFar=dp[2] - dp[4], dLoc=dp[3],
                                 life_alive=float(np.nansum(tr[:, 0])), life_valid=float(np.nansum((tr[:, 0] == 1) & (tr[:, 2] <= MATCH))),
                                 life_far=float(np.nansum((tr[:, 0] == 1) & (tr[:, 3] > 4.0))),
                                 **{f"p_{k}": float(x) for k, x in pr.items()}))
    out = dict(arm=args.arm, scenes=len(D), n_cand=len(recs), ap_base=ap0, n_all=int(n_all), p_target=p_target,
               thr=float(thr))
    if not recs:
        json.dump(out, open(args.out, "w"), indent=1)
        return
    keysr = ["dAP", "dTP", "dFP", "dG4", "dMissed", "dFalseFar", "dFalseNear"]
    arr = {k: np.array([r[k] for r in recs]) for k in recs[0] if not isinstance(recs[0][k], list)}
    out["realised_mean"] = {k: float(arr[k].mean()) for k in keysr}
    out["executed_realised_mean"] = {k: float(arr[k][arr["executed"] == 1].mean()) for k in keysr}
    out["frac_executed_dAP_neg"] = float((arr["dAP"][arr["executed"] == 1] < 0).mean())
    # alignment of objective predictions (negative cost delta = predicted benefit) with realised effects
    preds = [k for k in arr if k.startswith("p_") and k not in ("p_r", "p_bits", "p_prio")]
    al = {}
    for p in preds + ["p_prio", "p_r"]:
        if p not in arr:
            continue
        sgn = 1.0 if p in ("p_q3", "p_prio", "p_r") else -1.0      # larger = predicted more useful
        s = sgn * arr[p]
        al[p] = dict(spearman_dAP=spearman(s, arr["dAP"]), spearman_dG4=spearman(s, arr["dG4"]),
                     spearman_dFalseFar=spearman(s, arr["dFalseFar"]), auc_dAP_pos=auc(s, arr["dAP"] > 0))
    out["alignment_candidate_level"] = al
    # decision level: realised regret of each objective's argmax among candidates with predictions (vs best realised)
    dec_groups = {}
    for i, r in enumerate(recs):
        dec_groups.setdefault((r["si"], r["rx"], r["f"]), []).append(i)
    reg = {p: [] for p in preds}
    for g, ii in dec_groups.items():
        ii = [i for i in ii if all(np.isfinite(arr[p][i]) for p in preds)]
        if len(ii) < 2:
            continue
        best = max(arr["dAP"][i] for i in ii + [])
        best = max(best, 0.0)                                   # SKIP realised 0
        for p in preds:
            sgn = 1.0 if p == "p_q3" else -1.0
            j = max(ii, key=lambda i: sgn * arr[p][i])
            choose_skip = (sgn * arr[p][j] <= 0) if p != "p_q3" else False
            val = 0.0 if choose_skip else arr["dAP"][j]
            reg[p].append(best - val)
    out["decision_regret_dAP"] = {p: dict(mean=float(np.mean(v)), n=len(v)) for p, v in reg.items() if v}
    # lifetime of executed messages
    out["executed_lifetime"] = dict(alive_frames=float(arr["life_alive"][arr["executed"] == 1].mean()),
                                    valid_frames=float(arr["life_valid"][arr["executed"] == 1].mean()),
                                    far_frames=float(arr["life_far"][arr["executed"] == 1].mean()))
    json.dump(dict(out, records=recs if args.records else None), open(args.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["drift", "pair"])
    ap.add_argument("dir")
    ap.add_argument("out")
    ap.add_argument("--fit", default=None)
    ap.add_argument("--arm", default="greedy-objt-L0")
    ap.add_argument("--p_target", default=None)
    ap.add_argument("--records", action="store_true")
    a = ap.parse_args()
    drift(a) if a.mode == "drift" else pair(a)
