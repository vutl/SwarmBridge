"""Learned Q/C phase 1b trainer: qc_train.py plus
  * optional receiver-footprint features (--fp; iswm FEAT_NAMES 21..23, charged FP_BITS per link-frame in closed loop),
  * counterfactual heads: ucf = P(delivering this message alone makes the GT car covered at realised arrival),
    fpcf = P(it adds an unmatched false track) (paired send/no-send labels from iswm logging, privileged future in labels
    only; features stay causal),
  * rare-event metrics: PR-AUC (average precision), lift@K, reliability bins,
  * factorised Q*C vs direct U under shift: reduced training scenes, held-out delay regime, held-out logging policy,
    several MLP seeds.
Log row layout (iswm): [seed f j i tid] x0..x20 [Y M Mp sent] fp_dm fp_dc fp_n Ucf FPcf  (cols 30.. only in new logs).
usage: python qc_train2.py <log npz>... --out_heads h.npz --out_json m.json [--fp] [--seeds 0 1 2]
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qc_train import FEAT_NAMES, export, fit, link_keys, load, metrics, prec_at_k

warnings.filterwarnings("ignore")
IY, IM, ISENT, IUCF, IFPCF = 26, 27, 29, 33, 34


def rare(y, p, base):
    out = metrics(y, p)
    if len(np.unique(y)) == 2:
        out["PR_AUC"] = float(average_precision_score(y, p))
        q = np.quantile(p, np.linspace(0, 1, 11))
        b = np.clip(np.searchsorted(q, p, side="right") - 1, 0, 9)
        out["rel_bins"] = [[float(p[b == k].mean()), float(y[b == k].mean()), int((b == k).sum())] for k in range(10)
                           if (b == k).any()]
    return out


def rank(keys, target, score, base):
    r = prec_at_k(keys, target, score)
    for k in ("P@1", "P@2", "P@4"):
        r["lift" + k[1:]] = r[k] / base if base > 0 else float("nan")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--out_heads", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--fp", action="store_true")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--kind", default="mlp")
    ap.add_argument("--no_shift", action="store_true")
    a = ap.parse_args()
    R, A, arm_names = load(a.logs)
    has_new = R.shape[1] >= 35
    cols = list(range(5, 26)) + ([30, 31, 32] if a.fp else [])
    if a.fp and not has_new:
        raise SystemExit("--fp needs logs with footprint columns")
    feat_idx = np.array(list(range(21)) + ([21, 22, 23] if a.fp else []))
    X = R[:, cols]
    Y, M = R[:, IY], R[:, IM]
    U = ((Y == 1) & (M == 1)).astype(float)
    Ucf = R[:, IUCF] if has_new else None
    FPcf = R[:, IFPCF] if has_new else None
    keys = link_keys(R) * 64 + A
    scenes = np.unique(R[:, 0])
    rng = np.random.default_rng(0)
    fold_of = dict(zip(rng.permutation(scenes), np.arange(len(scenes)) % a.folds))
    fold = np.array([fold_of[s] for s in R[:, 0]])
    delay = np.array([arm_names[x].split("-")[1] for x in A])
    policy = np.array([arm_names[x].split("-")[0] for x in A])
    base = {"U": float(U.mean())}
    if has_new:
        ok = Ucf >= 0
        base["Ucf"] = float(Ucf[ok].mean())
        base["FPcf"] = float(FPcf[ok].mean())
    print(f"rows {len(R)} scenes {len(scenes)} fp {a.fp} new-cols {has_new} base {base}", flush=True)
    res = dict(rows=int(len(R)), scenes=int(len(scenes)), arms=arm_names, fp=a.fp,
               feat=[FEAT_NAMES[k] for k in range(21)] + (["fp_dm", "fp_dc", "fp_n"] if a.fp else []), base=base,
               runs={})

    def heads_fit(tr, seed):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6    # normalisation inside the training fold
        n = lambda Z: (Z - mu) / sd
        trq = tr & (Y == 1)
        H = {"c": fit(a.kind, n(X[tr]), Y[tr], seed), "q": fit(a.kind, n(X[trq]), M[trq], seed),
             "u": fit(a.kind, n(X[tr]), U[tr], seed)}
        if has_new:
            tc = tr & (Ucf >= 0)
            H["ucf"] = fit(a.kind, n(X[tc]), Ucf[tc], seed)
            H["fpcf"] = fit(a.kind, n(X[tc]), FPcf[tc], seed)
        return H, n

    def predict(H, n, te):
        Z = n(X[te])
        return {h: m.predict_proba(Z)[:, 1] for h, m in H.items()}

    def evaluate(te, P):
        out = {}
        k, u = keys[te], U[te]
        yv = Y[te] == 1
        out["C"] = rare(Y[te], P["c"], float(Y.mean()))
        out["Q|Y"] = rare(M[te][yv], P["q"][yv], float(M[Y == 1].mean()))
        out["U:u"] = rare(u, P["u"], base["U"])
        out["U:qc"] = rare(u, P["q"] * P["c"], base["U"])
        out["U:q3"] = rare(u, X[te, 12], base["U"])
        out["rank_U"] = {"q3": rank(k, u, X[te, 12], base["U"]), "q": rank(k, u, P["q"], base["U"]),
                         "qc": rank(k, u, P["q"] * P["c"], base["U"]), "u": rank(k, u, P["u"], base["U"])}
        if has_new:
            ok = Ucf[te] >= 0
            uc = Ucf[te][ok]
            out["Ucf:ucf"] = rare(uc, P["ucf"][ok], base["Ucf"])
            out["Ucf:u"] = rare(uc, P["u"][ok], base["Ucf"])
            out["Ucf:qc"] = rare(uc, (P["q"] * P["c"])[ok], base["Ucf"])
            out["Ucf:q3"] = rare(uc, X[te, 12][ok], base["Ucf"])
            out["FPcf:fpcf"] = rare(FPcf[te][ok], P["fpcf"][ok], base["FPcf"])
            sc = {"q3": X[te, 12], "qc": P["q"] * P["c"], "u": P["u"], "ucf": P["ucf"], "cf": P["ucf"] - P["fpcf"]}
            out["rank_Ucf"] = {s: rank(k[ok], uc, v[ok], base["Ucf"]) for s, v in sc.items()}
        return out

    def line(tag, o):
        r = o["rank_U"]
        s = (f"[{tag}] PR-AUC U: q3 {o['U:q3'].get('PR_AUC', 0):.3f} qc {o['U:qc'].get('PR_AUC', 0):.3f} "
             f"u {o['U:u'].get('PR_AUC', 0):.3f} | P@1 q3 {r['q3']['P@1']:.3f} qc {r['qc']['P@1']:.3f} u {r['u']['P@1']:.3f}")
        if "rank_Ucf" in o:
            c = o["rank_Ucf"]
            s += (f" || Ucf PR-AUC q3 {o['Ucf:q3'].get('PR_AUC', 0):.3f} u {o['Ucf:u'].get('PR_AUC', 0):.3f} "
                  f"ucf {o['Ucf:ucf'].get('PR_AUC', 0):.3f} | P@1 q3 {c['q3']['P@1']:.3f} u {c['u']['P@1']:.3f} "
                  f"ucf {c['ucf']['P@1']:.3f} cf {c['cf']['P@1']:.3f}")
        print(s, flush=True)

    for seed in a.seeds:
        # 1) scene-grouped cross-fit
        P = {}
        for k in range(a.folds):
            tr, te = fold != k, fold == k
            if not tr.any() or not te.any():
                continue
            H, n = heads_fit(tr, seed)
            for h, v in predict(H, n, te).items():
                P.setdefault(h, np.zeros(len(R)))[te] = v
        o = evaluate(np.ones(len(R), bool), P)
        res["runs"][f"crossfit_s{seed}"] = o
        line(f"cf s{seed}", o)
        if a.no_shift:
            continue
        te0 = fold == 0
        # 2) reduced training data (fraction of training scenes), test on fold 0
        trs = [s for s in scenes if fold_of[s] != 0]
        for frac in (0.1, 0.3, 1.0):
            keep = set(np.random.default_rng(seed).permutation(trs)[:max(2, int(frac * len(trs)))])
            tr = np.array([s in keep for s in R[:, 0]])
            H, n = heads_fit(tr, seed)
            o = evaluate(te0, predict(H, n, te0))
            res["runs"][f"frac{frac}_s{seed}"] = o
            line(f"frac {frac} s{seed}", o)
        # 3) held-out delay regime, 4) held-out logging policy (both on held-out scenes)
        for name, grp in (("delay", delay), ("policy", policy)):
            for g in np.unique(grp):
                tr = (grp != g) & (fold != 0)
                te = (grp == g) & te0
                if not tr.any() or not te.any():
                    continue
                H, n = heads_fit(tr, seed)
                o = evaluate(te, predict(H, n, te))
                res["runs"][f"heldout_{name}_{g}_s{seed}"] = o
                line(f"held-out {name} {g} s{seed}", o)
    # final heads on all rows (first seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    H, _ = heads_fit(np.ones(len(R), bool), a.seeds[0])
    kind = a.kind + ("fp" if a.fp else "")
    out = {f"{kind}_mu": mu, f"{kind}_sd": sd, f"{kind}_feat_idx": feat_idx}
    for h, m in H.items():
        export(m, kind, h, out)
    np.savez(a.out_heads, **out)
    json.dump(res, open(a.out_json, "w"), indent=1)
    print("saved", a.out_heads, a.out_json, "kind", kind)


if __name__ == "__main__":
    main()
