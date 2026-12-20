"""Receiver-belief arms, feature-only (offline) analysis on the PAIR5 labels (receiver-belief.md section 3).

Joins rxbelief.py features (RXB_OUT/rxb_<scene>.npz) to the A5 label cache (labels.npz: L, X, M, scene, arm, off) and
scores every candidate out of fold (4 scene folds over the train offsets, as a5_analyse.run_cv) with the A5 GBDT on:
  S                 sender-local features (FEAT_S);
  S+<factor>        S + one belief factor (held, validity, inflight, channel, geometry);
  S+AB              S + all analytic belief features;
  S+LB              S + learned belief C-hat: an MLP maps (S, AB) -> FEAT_C, cross-fitted (2 inner scene folds inside
                    the training folds, refit on all training folds for the test fold);
  S+FB<T><q>        S + feedback-digest features for T_fb in {1, 2, 4} and coarse/fine positions;
  S+C               diagnostic upper reference (privileged C block);
  S+C+AB            whether the belief adds anything once C is known.
Metrics per arm (pooled over folds): utility per decision at matched send fractions q (top-scored candidate of the top
q decisions, as a5_analyse.util_rate_curve), decision_eval at the training-fold threshold, and the recovered fraction
  rec(q) = (U(arm) - U(S)) / (U(S+C) - U(S)).
FB arms are also reported charged: the digest bits of the test decisions are converted into messages at the mean
message size and removed from the send budget at each q. Scene-cluster bootstrap (B = 1000) for U(arm) - U(S) and rec.
Belief accuracy (secondary): AUC of ab_pv_own / ab_pv for C 'held', R^2 of C-hat per C column, Spearman of ab_age vs
held_age on held rows. Output: runs/swarmwm/rxb/offline.json.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a5_analyse as AA  # noqa: E402
import rxbelief as RB  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
FEATDIR = Path(os.environ.get("RXB_OUT", "/home/uservutl/work/swarmwm/rxb/feats"))
OUTJ = ROOT / "runs/swarmwm/rxb/offline.json"
QS = (0.05, 0.1, 0.2, 0.3, 0.5)
NB = int(os.environ.get("RXB_NBOOT", "1000"))


def load():
    D = dict(np.load(AA.CACHE, allow_pickle=False))
    keep = D["off"] >= 0
    D = {k: (v[keep] if hasattr(v, "shape") and v.shape[:1] == keep.shape else v) for k, v in D.items()}
    n = len(D["L"])
    F = np.full((n, len(RB.FEATS)), np.nan, np.float32)
    idx = {(int(s), int(a), int(di), int(ci)): i for i, (s, a, di, ci) in
           enumerate(zip(D["scene"], D["arm"], D["M"][:, 0], D["M"][:, 3]))}
    fb = {}
    hit = 0
    for p in sorted(FEATDIR.glob("rxb_scene_*.npz")):
        z = np.load(p)
        assert [str(x) for x in z["feats"]] == RB.FEATS
        sc = int(z["scene"])
        for row, (ai, di, ci, r, f) in zip(z["F"], z["meta"]):
            i = idx.get((sc, int(ai), int(di), int(ci)))
            if i is not None:
                F[i] = row
                hit += 1
        for ai, r, T_fb, b, tot in z["fbbits"]:
            fb[(sc, int(ai), int(r), int(T_fb), int(b))] = float(tot)
    D["F"] = F
    D["has"] = ~np.isnan(F[:, 0])
    print(f"labels {n} rows, belief rows joined {hit}, scenes with features "
          f"{len(set(D['scene'][D['has']].tolist()))}", flush=True)
    return D, fb


def cluster_boot(diff_by_scene, nb=NB, seed=0):
    """diff_by_scene: (n_scenes, k) per-scene sums of numerator; returns mean and 95% CI of the per-decision mean."""
    g = np.random.default_rng(seed)
    num, den = diff_by_scene
    est = num.sum(0) / den.sum()
    bs = []
    for _ in range(nb):
        i = g.integers(0, len(den), len(den))
        bs.append(num[i].sum(0) / den[i].sum())
    bs = np.asarray(bs)
    return est, np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)


def per_scene_curve(score, U, gid, scene, qs, drop=None):
    """utility of the matched-rate rule per scene (numerators) and decision counts (denominator); q is global:
    the top q fraction of decisions by their best score sends (drop[q] messages removed from the budget)."""
    gid = np.unique(gid, return_inverse=True)[1].ravel()
    order = np.lexsort((-score, gid))
    g_s = gid[order]
    top = order[np.r_[True, g_s[1:] != g_s[:-1]]]
    s, u, sc = score[top], U[top], scene[top]
    o = np.argsort(-s, kind="stable")
    scenes = np.unique(scene)
    pos = {x: i for i, x in enumerate(scenes)}
    num = np.zeros((len(scenes), len(qs)))
    den = np.zeros(len(scenes))
    for x in sc:
        den[pos[x]] += 1
    for j, q in enumerate(qs):
        k = max(0, int(round(q * len(o))) - (0 if drop is None else int(round(drop[j]))))
        for t in o[:k]:
            num[pos[sc[t]], j] += u[t]
    return num, den


def main():
    from scipy.stats import spearmanr
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import roc_auc_score
    D, fbb = load()
    m = D["has"]
    feats = [str(x) for x in D["feats"]]
    labs = [str(x) for x in D["labs"]]
    nS = feats.index("frames_rem") + 1
    iC = [feats.index(c) for c in AA_FEAT_C()]
    X = np.nan_to_num(D["X"][m].astype(np.float64), nan=0.0, posinf=1e6, neginf=-1e6)
    F = np.nan_to_num(D["F"][m].astype(np.float64), nan=-1.0, posinf=1e6, neginf=-1e6)
    U = D["L"][m][:, labs.index("dU")].astype(np.float64)
    scene, arm, off, M = D["scene"][m], D["arm"][m], D["off"][m], D["M"][m]
    gid = AA.groups_of(dict(scene=scene, arm=arm, M=M))
    S = X[:, :nS]
    Cb = X[:, iC]
    fi = {n: i for i, n in enumerate(RB.FEATS)}
    cols = lambda names: F[:, [fi[n] for n in names]]  # noqa: E731
    AB = cols(RB.F_BELIEF)
    sets = {"S": S, "S+C": np.c_[S, Cb], "S+AB": np.c_[S, AB], "S+C+AB": np.c_[S, Cb, AB]}
    for fac, names in RB.FACTORS.items():
        sets[f"S+{fac}"] = np.c_[S, cols(names)]
    for T_fb, b in RB.FB_GRID:
        tag = f"fb{T_fb}{b[0]}"
        sets[f"S+FB{T_fb}{b[0]}"] = np.c_[S, cols([f"{tag}_{n}" for n in RB.F_FB1])]
    # learned belief C-hat (cross-fitted)
    Chat = np.zeros_like(Cb)
    XA = np.c_[S, AB]
    for fold in AA.FOLDS:
        te = np.isin(off, fold)
        tr = ~te
        Chat[te] = AA.mlp_fit_predict(XA[tr], Cb[tr], XA[te], groups=scene[tr])
    sets["S+LB"] = np.c_[S, Chat]
    sets["S+AB+LB"] = np.c_[S, AB, Chat]
    # inner cross-fit for the training side of S+LB (avoids fitting the outer GBDT on in-sample C-hat)
    Chat_in = {}
    for fi_, fold in enumerate(AA.FOLDS):
        te = np.isin(off, fold)
        trs = np.nonzero(~te)[0]
        sc_tr = np.unique(scene[trs])
        half = set(np.random.default_rng(fi_).permutation(sc_tr)[:len(sc_tr) // 2].tolist())
        h = np.array([x in half for x in scene[trs]])
        out = np.zeros((len(trs), Cb.shape[1]))
        for a_, b_ in ((h, ~h), (~h, h)):
            out[b_] = AA.mlp_fit_predict(XA[trs][a_], Cb[trs][a_], XA[trs][b_], groups=scene[trs][a_])
        Chat_in[fi_] = (trs, out)
    oof = {}
    thr_res = {}
    for name, Xs in sets.items():
        pred = np.zeros(len(U))
        des = []
        for fi_, fold in enumerate(AA.FOLDS):
            te = np.isin(off, fold)
            tr = ~te
            Xtr = Xs[tr].copy()
            if name in ("S+LB", "S+AB+LB"):
                trs, ch = Chat_in[fi_]
                Xtr[:, -Cb.shape[1]:] = ch
            g = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(Xtr, U[tr])
            pred[te] = g.predict(Xs[te])
            thr = AA.fit_thr(g.predict(Xtr), U[tr], gid[tr])
            des.append(AA.decision_eval(pred[te], U[te], gid[te], thr)[0])
        oof[name] = pred
        thr_res[name] = {k: float(np.mean([d[k] for d in des])) for k in des[0]}
        print(f"{name}: U/dec at thr {thr_res[name]['U_sum_per_dec']:.4f} send {thr_res[name]['send_rate']:.3f}",
              flush=True)
    # matched-rate curves with cluster bootstrap
    curves = {n: per_scene_curve(p, U, gid, scene, QS) for n, p in oof.items()}
    curves["oracle"] = per_scene_curve(U, U, gid, scene, QS)
    # charged FB: digest bits of the test decisions -> messages at the mean message size
    n_dec = len(np.unique(gid))
    mean_bits = float(np.mean(M[:, 4][M[:, 4] > 0]))
    pairs = set(zip(scene.tolist(), arm.tolist()))
    for T_fb, b in RB.FB_GRID:
        bb = RB.FB_Q[b][1]
        tot = sum(fbb.get((s_, a_, r, T_fb, bb), 0.0) for s_, a_ in pairs for r in range(5))
        drop = [tot / mean_bits] * len(QS)
        curves[f"S+FB{T_fb}{b[0]}:charged"] = per_scene_curve(oof[f"S+FB{T_fb}{b[0]}"], U, gid, scene, QS, drop)
        thr_res[f"S+FB{T_fb}{b[0]}"]["fb_msgs_per_dec"] = tot / mean_bits / n_dec
    base_num, den = curves["S"]
    c_num, _ = curves["S+C"]
    res = {}
    for n, (num, _) in curves.items():
        e, lo, hi = cluster_boot((num, den))
        d, dlo, dhi = cluster_boot((num - base_num, den))
        g = np.random.default_rng(1)
        rec = (num.sum(0) - base_num.sum(0)) / np.maximum(c_num.sum(0) - base_num.sum(0), 1e-12)
        rb = []
        for _ in range(NB):
            i = g.integers(0, len(den), len(den))
            rb.append((num[i].sum(0) - base_num[i].sum(0)) / np.maximum(c_num[i].sum(0) - base_num[i].sum(0), 1e-12))
        rb = np.asarray(rb)
        res[n] = {str(q): dict(U=float(e[j]), U_lo=float(lo[j]), U_hi=float(hi[j]), dS=float(d[j]),
                               dS_lo=float(dlo[j]), dS_hi=float(dhi[j]), rec=float(rec[j]),
                               rec_lo=float(np.percentile(rb[:, j], 2.5)), rec_hi=float(np.percentile(rb[:, j], 97.5)))
                  for j, q in enumerate(QS)}
    # belief accuracy
    held = Cb[:, AA_FEAT_C().index("held")] > 0
    acc = {}
    for n in ("ab_pv_own", "ab_pv"):
        acc[f"auc_{n}_held"] = float(roc_auc_score(held, F[:, fi[n]]))
    acc["r2_Chat"] = {c: float(1 - np.mean((Chat[:, j] - Cb[:, j]) ** 2) / max(np.var(Cb[:, j]), 1e-12))
                      for j, c in enumerate(AA_FEAT_C())}
    if held.any():
        acc["spearman_ab_age_held_age"] = float(spearmanr(F[held, fi["ab_age"]],
                                                          Cb[held, AA_FEAT_C().index("held_age")]).correlation)
    no = Cb[:, AA_FEAT_C().index("near_own")]
    if 0 < no.mean() < 1:
        acc["auc_geo_dr_near_own"] = float(roc_auc_score(no > 0, -F[:, fi["geo_dr"]]))
    out = dict(n_rows=int(len(U)), n_dec=int(n_dec), n_scenes=int(len(np.unique(scene))), qs=QS,
               mean_msg_bits=mean_bits, curves=res, at_thr=thr_res, belief_acc=acc,
               note="offline feature-only; U = dTP - dFP over the scene remainder (PAIR5); held-out = OOF scenes")
    OUTJ.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUTJ, "w"), indent=1)
    print(json.dumps({n: {q: (round(v["dS"], 4), round(v["rec"], 3)) for q, v in r.items()} for n, r in res.items()},
                     indent=0), flush=True)
    print(json.dumps(acc, indent=0), flush=True)


def AA_FEAT_C():
    return ["held", "held_age", "held_std", "held_u", "log_d2min", "eumin", "near_u", "near_score", "near_own", "n2",
            "n4", "infl_key", "infl_near", "u0", "s_rx"]


if __name__ == "__main__":
    main()
