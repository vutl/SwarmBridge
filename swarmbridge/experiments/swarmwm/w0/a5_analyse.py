"""A5 offline analysis (pre-registration reports/phases/2026-12-15_cisdm/a5-prereg.md sections 2d, 4, 5).

Steps (all on the 93 A5 train scenes; design / val / test scenes never read):
  labels    s_op from the BG logged trajectories (max-recall threshold with pooled precision >= p_target of planner v3),
            then per candidate: dTP, dFP, dFP_far, dG4, dE_loc, L_valid, L_drift, dU (beta 1 and 0.5) vs SKIP.
  diag      label variance, rankability (span > 0), sign agreement of frame-0 candidates across behaviour policies,
            diagnostic oracles O-local (per decision) and the utility-rate curve of O-budget.
  cv        4 scene-grouped folds by offset pairs: classical scores (r, age, covariance, analytic lifetime, q3u score,
            greedy-v3 cost) and learned models (ridge, logistic, GBDT, MLP multitask) on feature sets S, S+C, S+C+G.
            Metrics per held-out fold: normalised / raw regret, top-1, SEND-vs-SKIP AUC, signed-utility AUC / PR-AUC,
            within-decision Spearman (mean), pooled Spearman (diagnostic), utility-rate curve.
Output: runs/swarmwm/a5/offline.json (+ labels cache outside git).
"""
import argparse
import glob
import gzip
import json
import math
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[4]
PAIR = os.environ.get("A5_OUT", "/home/uservutl/work/swarmwm/a5/pair5")
CACHE = os.environ.get("A5_CACHE", "/home/uservutl/work/swarmwm/a5/labels.npz")
RES = ROOT / "runs/swarmwm/a5"
OFFS = [1, 2, 4, 5, 7, 8, 10, 11]
FOLDS = [(1, 2), (4, 5), (7, 8), (10, 11)]
ARMS = ["greedy-objt-L0-Rc0.1-Osn7", "q3u-T9.21-Rc0.1", "rand-P0.3-Rc0.1"]
LAB = ["dTP", "dFP", "dFP_far", "dG4", "dE_loc", "L_valid", "L_drift", "dU", "dU05", "dTP_G1", "dTP_G2", "dTP_G3",
       "dTP_G5", "dU_k4"]
DT = 0.5


def s_op_from_base(files, p_target):
    sc, tp = [], []
    for f in files:
        d = pickle.load(gzip.open(f, "rb"))
        for a in d["base"].values():
            sc.append(a[:, 0])
            tp.append(a[:, 1] >= 0)
    sc, tp = np.concatenate(sc), np.concatenate(tp)
    o = np.argsort(-sc, kind="stable")
    ctp = np.cumsum(tp[o])
    prec = ctp / np.arange(1, len(o) + 1)
    ok = np.nonzero(prec >= p_target)[0]
    k = ok.max() if len(ok) else 0
    return float(sc[o][k]), dict(precision=float(prec[k]), recall_tp=int(ctp[k]), n=int(len(o)))


def frame_counts(a, s_op):
    m = a[:, 0] >= s_op
    tp = m & (a[:, 1] >= 0)
    fp = m & (a[:, 1] < 0)
    g = a[:, 2].astype(int)
    return dict(tp=int(tp.sum()), fp=int(fp.sum()), far=int((fp & (a[:, 4] > 4.0)).sum()),
                **{f"g{k}": int((tp & (g == k)).sum()) for k in (1, 2, 3, 4, 5)},
                loc={int(gi): float(e) for gi, e in zip(a[tp, 1], a[tp, 3])})


def labels_file(args):
    f, s_op = args
    d = pickle.load(gzip.open(f, "rb"))
    rows, X, meta = [], [], []
    for di, dec in enumerate(d["decisions"]):
        ev0 = [frame_counts(a, s_op) for a in dec["evals"][0]]
        for ci, key in enumerate(dec["keys"]):
            if key is None:
                continue
            ev = [frame_counts(a, s_op) for a in dec["evals"][ci]]
            dTP = sum(e["tp"] - b["tp"] for e, b in zip(ev, ev0))
            dFP = sum(e["fp"] - b["fp"] for e, b in zip(ev, ev0))
            dfar = sum(e["far"] - b["far"] for e, b in zip(ev, ev0))
            dg = {k: sum(e[f"g{k}"] - b[f"g{k}"] for e, b in zip(ev, ev0)) for k in (1, 2, 3, 4, 5)}
            dloc = 0.0
            for e, b in zip(ev, ev0):
                common = set(e["loc"]) & set(b["loc"])
                dloc += sum(e["loc"][g] - b["loc"][g] for g in common)
            tr = dec["traces"][ci]
            lv = int(((tr[:, 0] == 1) & (tr[:, 2] <= 2.0)).sum()) if len(tr) else 0
            ld = int(((tr[:, 0] == 1) & (tr[:, 3] > 4.0)).sum()) if len(tr) else 0
            k4 = min(4, len(ev))
            dU4 = sum(ev[k]["tp"] - ev0[k]["tp"] - (ev[k]["fp"] - ev0[k]["fp"]) for k in range(k4))
            rows.append([dTP, dFP, dfar, dg[4], dloc, lv, ld, dTP - dFP, dTP - 0.5 * dFP, dg[1], dg[2], dg[3], dg[5],
                         dU4])
            X.append(dec["X"][ci])
            fl = dec["flags"][ci]
            meta.append([di, dec["r"], dec["f"], ci, int(dec["bits"][ci]), int(key == dec["executed"]),
                         int("short" in fl), int("rand" in fl), key[0], key[1]])
    return d["scene"], d.get("off", -1), d["arm"], np.asarray(rows, np.float32).reshape(-1, len(LAB)), \
        np.asarray(X, np.float32), np.asarray(meta, np.int32).reshape(-1, 10), d["feats"]


def build_labels(procs):
    files = sorted(glob.glob(os.path.join(PAIR, "pair5_*.pkl.gz")))
    p_target = json.load(open(ROOT / "runs/swarmwm/planning3/p3a2.json"))["p_target"]
    bg = [f for f in files if os.environ.get("A5_SOP_ARM", ARMS[0]) in os.path.basename(f)]
    s_op, sinfo = s_op_from_base(bg, p_target)
    out = dict(L=[], X=[], M=[], scene=[], arm=[], off=[])
    with Pool(procs) as pool:
        for scene, off, arm, L, X, M, feats in pool.imap_unordered(labels_file, [(f, s_op) for f in files]):
            if not len(L):
                continue
            out["L"].append(L)
            out["X"].append(X)
            out["M"].append(M)
            n = len(L)
            out["scene"].append(np.full(n, int(scene.split("_")[1]), np.int32))
            out["arm"].append(np.full(n, ARMS.index(arm) if arm in ARMS else len(ARMS), np.int8))   # aggregation-round arm = 3
            out["off"].append(np.full(n, off, np.int8))
    cat = {k: np.concatenate(v) for k, v in out.items()}
    np.savez_compressed(CACHE, **cat, feats=np.array(feats), labs=np.array(LAB), s_op=s_op, p_target=p_target)
    return dict(s_op=s_op, p_target=p_target, s_op_info=sinfo, n_files=len(files), n_cands=int(len(cat["L"])))


# ----------------------------------------------------------------------------- decision-level metrics
def groups_of(D):
    """unique decision id per (scene, arm, decision index)."""
    key = D["scene"].astype(np.int64) * 10_000_000 + D["arm"].astype(np.int64) * 100_000 + D["M"][:, 0]
    _, gid = np.unique(key, return_inverse=True)
    return gid.ravel()


def decision_eval(score, U, gid, thr):
    """chosen per decision = argmax score among candidates if max score > thr, else SKIP (U = 0)."""
    gid = np.unique(gid, return_inverse=True)[1].ravel()          # re-index (a CV fold holds a subset)
    order = np.lexsort((-score, gid))
    g_s = gid[order]
    first = np.r_[True, g_s[1:] != g_s[:-1]]
    top = order[first]                                                   # best-scored candidate per decision
    ng = gid.max() + 1
    best_u = np.zeros(ng)
    np.maximum.at(best_u, gid, U)                                        # includes SKIP = 0
    min_u = np.zeros(ng)
    np.minimum.at(min_u, gid, U)
    send = score[top] > thr
    chosen = np.where(send, U[top], 0.0)
    span = best_u - min_u
    reg = best_u - chosen
    ok = span > 0
    return dict(norm_regret=float(np.mean(reg[ok] / span[ok])) if ok.any() else float("nan"),
                raw_regret=float(reg.mean()), top1=float(np.mean(np.isclose(chosen, best_u))),
                send_rate=float(send.mean()), U_sum_per_dec=float(chosen.mean()),
                oracle_U_per_dec=float(best_u.mean())), top, best_u


def fit_thr(score, U, gid):
    """threshold maximising sum of chosen U (training folds)."""
    order = np.lexsort((-score, gid))
    g_s = gid[order]
    top = order[np.r_[True, g_s[1:] != g_s[:-1]]]
    s, u = score[top], U[top]
    o = np.argsort(-s)
    cs = np.cumsum(u[o])
    k = int(np.argmax(np.r_[0.0, cs]))
    return float(s[o][k - 1] - 1e-9) if k > 0 else float(s.max() + 1.0)


def rank_metrics(score, U, gid):
    gid = np.unique(gid, return_inverse=True)[1].ravel()          # re-index (a CV fold holds a subset)
    from scipy.stats import spearmanr
    from sklearn.metrics import average_precision_score, roc_auc_score
    pos = U > 0
    out = {}
    if 0 < pos.mean() < 1:
        out["signed_auc"] = float(roc_auc_score(pos, score))
        out["signed_prauc"] = float(average_precision_score(pos, score))
    sp = []
    order = np.argsort(gid, kind="stable")
    bounds = np.r_[0, np.nonzero(np.diff(gid[order]))[0] + 1, len(order)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = order[a:b]
        if len(idx) >= 3 and np.ptp(U[idx]) > 0 and np.ptp(score[idx]) > 0:
            sp.append(spearmanr(score[idx], U[idx]).correlation)
    out["within_spearman"] = float(np.mean(sp)) if sp else float("nan")
    out["n_rankable"] = len(sp)
    out["pooled_spearman"] = float(spearmanr(score, U).correlation)
    ng = gid.max() + 1
    smax = np.full(ng, -np.inf)
    np.maximum.at(smax, gid, score)
    umax = np.zeros(ng)
    np.maximum.at(umax, gid, U)
    lab = umax > 0
    if 0 < lab.mean() < 1:
        out["send_skip_auc"] = float(roc_auc_score(lab, smax))
    return out


def util_rate_curve(score, U, gid, qs=(0.1, 0.2, 0.3, 0.5, 0.7, 1.0)):
    gid = np.unique(gid, return_inverse=True)[1].ravel()          # re-index (a CV fold holds a subset)
    order = np.lexsort((-score, gid))
    g_s = gid[order]
    top = order[np.r_[True, g_s[1:] != g_s[:-1]]]
    ng = gid.max() + 1
    best = np.zeros(ng)
    np.maximum.at(best, gid, U)
    s, u = score[top], U[top]
    o = np.argsort(-s)
    ob = np.sort(best)[::-1]
    res = {}
    for q in qs:
        k = max(1, int(round(q * len(o))))
        res[str(q)] = dict(model=float(u[o][:k].sum() / ng), oracle=float(ob[:k].sum() / ng))
    return res


# ----------------------------------------------------------------------------- scores
def validity_fn():
    import planning3 as P3
    return P3.validity


def classical_scores(X, feats):
    c = {n: X[:, feats.index(n)] for n in feats}
    r = c["r_exist"]
    out = {"r_only": r, "age_only": c["ack_age"] + 1e-3 * r,
           "cov_only": np.where(c["held"] > 0, c["held_std"] / np.maximum(c["std0"], 1e-3), 1e6) + 1e-3 * r,
           "q3u_score": c["log_d2min"], "greedy_v3": -c["g_dcost"]}
    val = validity_fn()
    lt = np.zeros(len(r))
    for i in range(len(r)):
        H = int(min(c["frames_rem"][i], 10))
        sp, s0 = float(c["speed"][i]), float(c["std0"][i])
        g = 1.5 ** 2 * c["held_age"][i] ** 4 / 4 + (0.5 * c["held_age"][i]) ** 2
        s0h = math.sqrt(max(float(c["held_std"][i]) ** 2 - 2 * g, 1e-6))
        tot = 0.0
        for tau in range(H + 1):
            un = val("rx", tau * DT, sp, s0)
            uh = val("rx", float(c["held_age"][i]) + tau * DT, sp, s0h) if c["held"][i] > 0 else 0.0
            tot += max(un - uh, 0.0)
        lt[i] = r[i] * tot
    out["analytic_lifetime"] = lt
    return out


def mlp_fit_predict(Xtr, Ytr, Xte, seed=0, val_frac=0.15, groups=None, on_done=None):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(int(os.environ.get("A5_THREADS", "4")))
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    ysd = Ytr.std(0) + 1e-6
    g = np.random.default_rng(seed)
    ug = np.unique(groups)
    vg = set(g.choice(ug, max(1, int(val_frac * len(ug))), replace=False).tolist())
    va = np.array([x in vg for x in groups])
    tr = ~va
    Xt = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    Yt = torch.tensor(Ytr / ysd, dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], 64), torch.nn.SiLU(), torch.nn.Linear(64, 64),
                              torch.nn.SiLU(), torch.nn.Linear(64, Ytr.shape[1]))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    lossf = torch.nn.HuberLoss()
    best, state, bad = np.inf, None, 0
    itr, iva = np.nonzero(tr)[0], np.nonzero(va)[0]
    for ep in range(60):
        net.train()
        perm = g.permutation(itr)
        for i in range(0, len(perm), 2048):
            j = torch.tensor(perm[i:i + 2048])
            opt.zero_grad()
            lossf(net(Xt[j]), Yt[j]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(lossf(net(Xt[iva]), Yt[iva]))
        if vl < best - 1e-6:
            best, bad, state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 5:
                break
    net.load_state_dict(state)
    if on_done is not None:
        on_done(net)
    with torch.no_grad():
        P = net(torch.tensor((Xte - mu) / sd, dtype=torch.float32)).numpy() * ysd
    return P


def run_cv(feat_sets_only=None):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import LogisticRegression, Ridge
    D = dict(np.load(CACHE, allow_pickle=False))
    feats = [str(x) for x in D["feats"]]
    labs = [str(x) for x in D["labs"]]
    X, L = D["X"].astype(np.float64), D["L"].astype(np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)
    U = L[:, labs.index("dU")]
    gid = groups_of(D)
    nS = feats.index("frames_rem") + 1
    sets = {"S": list(range(nS)), "S+C": list(range(len(feats) - 1)), "S+C+G": list(range(len(feats)))}
    heads = ["dTP", "dFP", "dFP_far", "dG4", "dE_loc", "L_valid", "dU"]
    Yh = L[:, [labs.index(h) for h in heads]]
    cls = classical_scores(X, feats)
    res = {}
    for fi, fold in enumerate(FOLDS):
        te = np.isin(D["off"], fold)
        tr = ~te & (D["off"] >= 0)
        sc_scene = D["scene"]
        scores = {f"classical:{k}": v for k, v in cls.items()}
        for sn, cols in sets.items():
            if feat_sets_only and sn not in feat_sets_only:
                continue
            Xs = X[:, cols]
            mu, sd = Xs[tr].mean(0), Xs[tr].std(0) + 1e-6
            Z = (Xs - mu) / sd
            scores[f"ridge:{sn}"] = Ridge(alpha=1.0).fit(Z[tr], U[tr]).predict(Z)
            scores[f"logistic:{sn}"] = LogisticRegression(max_iter=500, C=1.0).fit(Z[tr], U[tr] > 0) \
                .decision_function(Z)
            scores[f"gbdt:{sn}"] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                                 random_state=0).fit(Xs[tr], U[tr]).predict(Xs)
            P = mlp_fit_predict(Xs[tr], Yh[tr], Xs, groups=sc_scene[tr])
            scores[f"mlp:{sn}"] = P[:, heads.index("dU")]
        scores["oracle:O-local"] = U.copy()
        for name, s in scores.items():
            thr = fit_thr(s[tr], U[tr], gid[tr])
            de, _, _ = decision_eval(s[te], U[te], gid[te], thr)
            rm = rank_metrics(s[te], U[te], gid[te])
            cur = util_rate_curve(s[te], U[te], gid[te])
            per_arm = {}
            for ai, arm in enumerate(ARMS):
                m = te & (D["arm"] == ai)
                if m.any():
                    per_arm[arm] = decision_eval(s[m], U[m], gid[m], thr)[0]
            res.setdefault(name, []).append(dict(fold=fi, thr=thr, **de, **rm, curve=cur, per_arm=per_arm))
        print(f"fold {fi} done", flush=True)
    summ = {}
    for name, rows in res.items():
        keys = [k for k in rows[0] if isinstance(rows[0][k], float)]
        summ[name] = {k: float(np.nanmean([r[k] for r in rows])) for k in keys}
    return dict(per_fold=res, mean=summ)


def diagnostics():
    D = dict(np.load(CACHE, allow_pickle=False))
    labs = [str(x) for x in D["labs"]]
    L = D["L"].astype(np.float64)
    U = L[:, labs.index("dU")]
    gid = groups_of(D)
    ng = gid.max() + 1
    out = dict(n_cands=int(len(U)), n_decisions=int(ng))
    out["label_mean_sd"] = {l: [float(L[:, i].mean()), float(L[:, i].std())] for i, l in enumerate(labs)}
    best, worst = np.zeros(ng), np.zeros(ng)
    np.maximum.at(best, gid, U)
    np.minimum.at(worst, gid, U)
    out["rankable_frac"] = float(np.mean(best - worst > 0))
    out["frac_dec_best_send_positive"] = float(np.mean(best > 0))
    ex = D["M"][:, 5] == 1
    for ai, arm in enumerate(ARMS):
        m = D["arm"] == ai
        gm = np.unique(gid[m])
        out[f"behaviour|{arm}"] = dict(exec_U_per_dec=float(U[m & ex].sum() / len(gm)),
                                       oracle_U_per_dec=float(best[gm].mean()),
                                       exec_negative_frac=float(np.mean(U[m & ex] < 0)) if (m & ex).any() else None,
                                       n_dec=int(len(gm)))
    # sign agreement of identical frame-0 decisions across behaviour policies (state identical at f = 0)
    f0 = D["M"][:, 2] == 0
    key = {}
    for i in np.nonzero(f0)[0]:
        k = (int(D["scene"][i]), int(D["M"][i, 1]), int(D["M"][i, 8]), int(D["M"][i, 9]))
        key.setdefault(k, {})[int(D["arm"][i])] = U[i]
    agree = [np.sign(v[0]) == np.sign(v[a]) for v in key.values() for a in (1, 2) if 0 in v and a in v]
    out["f0_sign_agreement_vs_BG"] = dict(frac=float(np.mean(agree)) if agree else None, n=len(agree))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["labels", "diag", "cv", "all"], default="all")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    path = RES / os.environ.get("A5_RESFILE", "offline.json")
    res = json.load(open(path)) if path.exists() else {}
    if a.stage in ("labels", "all"):
        res["labels"] = build_labels(a.procs)
        print(res["labels"], flush=True)
    if a.stage in ("diag", "all"):
        res["diag"] = diagnostics()
        print(json.dumps(res["diag"], indent=1)[:3000], flush=True)
    if a.stage in ("cv", "all"):
        res["cv"] = run_cv()
    res["design"] = "reports/phases/2026-12-15_cisdm/a5-prereg.md"
    json.dump(res, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
