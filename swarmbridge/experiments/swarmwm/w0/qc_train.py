"""Learned receiver-knowledge (Q) and reliability (C) heads for ISWM (phase 1: LR + MLP on causal sender-side features).

Labels (per candidate = sender j, track k, receiver i, frame f; logged by iswm.py with ISWM_LOG_FRAC > 0):
  Y = 1 if the sender track is valid (associated with a GT car present at f)       -> C = P(Y=1 | H), trained on all rows
  M = 1 if the receiver's current fused set does not cover that GT car (Y=1 only)  -> Q = P(M=1 | Y=1, H), trained on Y=1
  U = Y * M (direct joint value head)                                               -> U = P(Y=1, M=1 | H), all rows
so Q*C estimates P(Y=1, M=1 | H) and U is the unfactorised baseline.

Offline evaluation: 5-fold scene-grouped cross-fit (all logging policies of a scene in one fold) and leave-one-policy-out
(distribution shift between logging policies). Metrics: AUC, Brier, NLL, ECE (10 bins) and precision@K of truly-missing
valid objects among candidates of one link-frame (the decision the scheduler takes). Baseline scores: Q3 (Mahalanobis
distance to the receiver's reports, the causal DEC-COMM-like rule), Q1 deviation, staleness.

Output: heads npz for iswm.py (ISWM_HEADS; mu, sd, <kind>_<head>_W<k>/_b<k>) and a metrics json.
usage: python qc_train.py <log npz> [<log npz> ...] --out_heads h.npz --out_json m.json
"""
import argparse
import json
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore")
FEAT = slice(5, 26)
IY, IM, IMP, ISENT = 26, 27, 28, 29
FEAT_NAMES = ["hits", "age_fr", "miss_fr", "det_score", "log_objt_var", "log_kf_tr", "speed", "n_own_10m", "n_own_30m",
              "ever_sent", "fr_since_sent", "q1_dev", "log_q3_d2", "q2_gated", "d_rep_min", "age_rep_near", "n_rep",
              "t_since_rx", "n_other_near", "d_hat", "f_cap"]


def load(paths, *, legacy_only=False):
    R, A, names = [], [], []
    for p in paths:
        with np.load(p) as z:
            rows = z["rows"]
            if rows.ndim != 2 or rows.shape[1] not in (ISENT + 1, ISENT + 6):
                raise ValueError(f"{p}: unsupported Q/C log shape {rows.shape}")
            if legacy_only:
                # The footprint and counterfactual fields extend the legacy schema.
                rows = rows[:, :ISENT + 1]
            if R and rows.shape[1] != R[0].shape[1]:
                raise ValueError(f"{p}: cannot mix Q/C log schemas for extended training")
            off = len(names)
            names += [str(x) for x in z["arms"]]
            R.append(rows.astype(np.float64))
            A.append(z["arm"].astype(int) + off)
    return np.concatenate(R), np.concatenate(A), names


def fit(kind, X, y, seed=0):
    if kind == "lr":
        m = LogisticRegression(C=1.0, max_iter=2000)
    else:
        m = MLPClassifier(hidden_layer_sizes=(64, 64), alpha=1e-4, batch_size=512, learning_rate_init=1e-3,
                          max_iter=60, early_stopping=True, validation_fraction=0.1, n_iter_no_change=6,
                          random_state=seed)
    m.fit(X, y)
    return m


def export(m, kind, head, H):
    if kind == "lr":
        H[f"{kind}_{head}_W0"] = m.coef_.T.astype(np.float64)
        H[f"{kind}_{head}_b0"] = m.intercept_.astype(np.float64)
    else:
        for k, (W, b) in enumerate(zip(m.coefs_, m.intercepts_)):
            H[f"{kind}_{head}_W{k}"] = W.astype(np.float64)
            H[f"{kind}_{head}_b{k}"] = b.astype(np.float64)


def metrics(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    out = dict(n=int(len(y)), pos=float(y.mean()))
    if len(np.unique(y)) < 2:
        return out
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs(y[bins == b].mean() - p[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
    out.update(AUC=float(roc_auc_score(y, p)), Brier=float(np.mean((p - y) ** 2)),
               NLL=float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), ECE=float(ece))
    return out


def prec_at_k(keys, target, score, ks=(1, 2, 4)):
    """per link-frame: rank candidates by score, precision of the top-K among link-frames with >= K candidates;
    also 'hit@1' among link-frames that contain at least one positive."""
    o = np.lexsort((-score, keys))
    keys, target = keys[o], target[o]
    starts = np.r_[0, np.flatnonzero(np.diff(keys)) + 1]
    ends = np.r_[starts[1:], len(keys)]
    res = {}
    for K in ks:
        v = [target[s:s + K].mean() for s, e in zip(starts, ends) if e - s >= K]
        res[f"P@{K}"] = float(np.mean(v)) if v else float("nan")
    v = [target[s] for s, e in zip(starts, ends) if target[s:e].any()]
    res["hit@1|pos"] = float(np.mean(v)) if v else float("nan")
    return res


def link_keys(R):
    # seed (scene), frame, sender, receiver, logging arm -> one int64 key
    return (((R[:, 0] * 1000 + R[:, 1]) * 5 + R[:, 2]) * 5 + R[:, 3]).astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--out_heads", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--kinds", nargs="+", default=["lr", "mlp"])
    a = ap.parse_args()
    R, A, arm_names = load(a.logs, legacy_only=True)
    X = R[:, FEAT]
    Y = R[:, IY]
    M = R[:, IM]
    U = (Y == 1) & (M == 1)
    keys = link_keys(R) * 64 + A
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    scenes = np.unique(R[:, 0])
    rng = np.random.default_rng(0)
    fold_of = dict(zip(rng.permutation(scenes), np.arange(len(scenes)) % a.folds))
    fold = np.array([fold_of[s] for s in R[:, 0]])
    print(f"rows {len(R)} scenes {len(scenes)} arms {arm_names} | Y {Y.mean():.3f} M|Y {M[Y == 1].mean():.3f} "
          f"U {U.mean():.4f}", flush=True)
    res = dict(rows=int(len(R)), scenes=int(len(scenes)), arms=arm_names, feat=FEAT_NAMES,
               rates=dict(Y=float(Y.mean()), M_given_Y=float(M[Y == 1].mean()), U=float(U.mean())), crossfit={},
               lopo={})
    # baseline scores (higher = more worth sending)
    base = {"Q3": X[:, 12], "Q1dev": X[:, 11], "stale": X[:, 10], "Q2_ungated": 1.0 - X[:, 13]}

    def evaluate(tag, te, pq, pc, pu):
        out = {}
        yv = Y[te] == 1
        out["C"] = metrics(Y[te], pc)
        out["Q|Y"] = metrics(M[te][yv], pq[yv])
        out["U"] = metrics(U[te].astype(float), pu)
        out["QxC->U"] = metrics(U[te].astype(float), pq * pc)
        out["rank_U"] = {"Q": prec_at_k(keys[te], U[te], pq), "QxC": prec_at_k(keys[te], U[te], pq * pc),
                         "U": prec_at_k(keys[te], U[te], pu), "C": prec_at_k(keys[te], U[te], pc)}
        out["rank_M|Y"] = {"Q": prec_at_k(keys[te][yv], M[te][yv], pq[yv])}
        for b, s in base.items():
            sb = s[te]
            out["rank_U"][b] = prec_at_k(keys[te], U[te], sb)
            out["rank_M|Y"][b] = prec_at_k(keys[te][yv], M[te][yv], sb[yv])
            out.setdefault("baseline_AUC", {})[b] = dict(
                U=float(roc_auc_score(U[te], sb)) if U[te].any() else float("nan"),
                M_given_Y=float(roc_auc_score(M[te][yv], sb[yv])) if (M[te][yv] == 1).any() else float("nan"))
        r = out["rank_U"]
        print(f"[{tag}] AUC C {out['C'].get('AUC', 0):.3f} Q|Y {out['Q|Y'].get('AUC', 0):.3f} "
              f"(Q3 {out['baseline_AUC']['Q3']['M_given_Y']:.3f}) U {out['U'].get('AUC', 0):.3f} "
              f"QxC {out['QxC->U'].get('AUC', 0):.3f} (Q3 {out['baseline_AUC']['Q3']['U']:.3f}) | P@1 U-target: "
              f"Q3 {r['Q3']['P@1']:.3f} Q {r['Q']['P@1']:.3f} QxC {r['QxC']['P@1']:.3f} U {r['U']['P@1']:.3f}",
              flush=True)
        return out

    for kind in a.kinds:
        pq, pc, pu = np.zeros(len(R)), np.zeros(len(R)), np.zeros(len(R))
        for k in range(a.folds):
            tr, te = fold != k, fold == k
            if not te.any() or not tr.any():
                continue
            trq = tr & (Y == 1)
            pc[te] = fit(kind, Xn[tr], Y[tr]).predict_proba(Xn[te])[:, 1]
            pq[te] = fit(kind, Xn[trq], M[trq]).predict_proba(Xn[te])[:, 1]
            pu[te] = fit(kind, Xn[tr], U[tr]).predict_proba(Xn[te])[:, 1]
        res["crossfit"][kind] = evaluate(f"{kind} crossfit", np.ones(len(R), bool), pq, pc, pu)
        res["crossfit"][kind]["by_arm"] = {}
        for ai, an in enumerate(arm_names):
            te = A == ai
            if te.any():
                res["crossfit"][kind]["by_arm"][an] = evaluate(f"{kind} cf {an}", te, pq[te], pc[te], pu[te])
        # leave-one-logging-policy-out (policy = Q-family without delay), still scene-grouped
        fams = sorted({n.split("-")[0] for n in arm_names})
        res["lopo"][kind] = {}
        for fam in fams:
            pol = np.array([arm_names[x].split("-")[0] == fam for x in A])
            tr = (~pol) & (fold != 0)
            te = pol & (fold == 0)
            if not te.any() or not tr.any():
                continue
            trq = tr & (Y == 1)
            pc_ = fit(kind, Xn[tr], Y[tr]).predict_proba(Xn[te])[:, 1]
            pq_ = fit(kind, Xn[trq], M[trq]).predict_proba(Xn[te])[:, 1]
            pu_ = fit(kind, Xn[tr], U[tr]).predict_proba(Xn[te])[:, 1]
            res["lopo"][kind][fam] = evaluate(f"{kind} lopo {fam}", te, pq_, pc_, pu_)
    # final heads on all rows
    H = dict(mu=mu, sd=sd)
    for kind in a.kinds:
        export(fit(kind, Xn, Y), kind, "c", H)
        export(fit(kind, Xn[Y == 1], M[Y == 1]), kind, "q", H)
        export(fit(kind, Xn, U), kind, "u", H)
    if "lr" in a.kinds:
        res["lr_coef_q"] = dict(zip(FEAT_NAMES, H["lr_q_W0"].ravel().tolist()))
        res["lr_coef_c"] = dict(zip(FEAT_NAMES, H["lr_c_W0"].ravel().tolist()))
    np.savez(a.out_heads, **H)
    json.dump(res, open(a.out_json, "w"), indent=1)
    print("saved", a.out_heads, a.out_json)


if __name__ == "__main__":
    main()
