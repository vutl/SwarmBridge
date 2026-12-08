"""Matched linear controls for W0-lite: is the learned gain over KF just a better linear estimator?

Arms (evaluated on exactly the val pairs of train_w0.py, same bootstrap vs KF-CV):
  LS-k   : least-squares constant-velocity line fit over the last k detected points (fixed-lag smoother), k chosen on
           train by mean error at 1-3 s;
  RIDGE  : ridge regression of the residual over KF-CV on the same causal features, with Delta interactions
           ([F, F*Delta, Delta, Delta^2]), closed form, lambda chosen on a train hold-out (by scene).
Usage: python -I linear_baselines.py <train npz> <val npz> <out json>
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_w0 as W  # noqa: E402

L, NH = W.L, W.NH


def ls_pred(F, dt, k):
    H = F[:, :L * NH].reshape(-1, L, NH)
    v_kf = F[:, L * NH:L * NH + 2]
    out = v_kf * dt[:, None]
    for i in range(len(F)):
        pts = [(-H[i, j, 2], H[i, j, 0], H[i, j, 1]) for j in range(L) if H[i, j, 3] > 0][:k]
        if len(pts) < 2:
            continue
        t = np.array([p[0] for p in pts])
        if t.max() - t.min() < 1e-3:
            continue
        X = np.c_[np.ones_like(t), t]
        coef, *_ = np.linalg.lstsq(X, np.array([[p[1], p[2]] for p in pts]), rcond=None)
        out[i] = coef[0] + coef[1] * dt[i]                     # line evaluated at +dt (offsets relative to KF pos)
    return out


def design(F, dt, mF, sF):
    Z = (F - mF) / sF
    d = dt[:, None]
    return np.hstack([Z, Z * d, d, d ** 2, np.ones_like(d)])


def main(train_npz, val_npz, out_json):
    Ftr, _, Ttr, Mtr = W.load(train_npz)
    Fv, _, Tv, Mv = W.load(val_npz)
    mF, sF = Ftr.mean(0), Ftr.std(0) + 1e-3
    rng = np.random.default_rng(0)
    a, k = W.pairs(Ttr, rng, one_per_anchor=True)
    dt = Ttr[a, k, 0]
    y = Ttr[a, k, 1:] - Ftr[a, L * NH:L * NH + 2] * dt[:, None]
    X = design(Ftr[a], dt, mF, sF)
    sc = Mtr[a, 0]
    hold = np.isin(sc, np.unique(sc)[::5])                     # 20 % of train scenes as hold-out
    best = None
    for lam in (1e-2, 1e0, 1e2, 1e4):
        Xa, ya = X[~hold], y[~hold]
        w = np.linalg.solve(Xa.T @ Xa + lam * np.eye(X.shape[1]), Xa.T @ ya)
        e = np.abs(X[hold] @ w - y[hold]).sum(1).mean()       # L1 (robust to label noise), matches the Laplace fit
        print(f"ridge lam {lam}: holdout L1 {e:.3f}", flush=True)
        if best is None or e < best[0]:
            best = (e, lam)
    lam = best[1]
    w = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)
    # LS window chosen on train (subsample for speed)
    sub = rng.choice(len(a), min(60000, len(a)), replace=False)
    ks = {}
    for kk in (2, 3, 4, 5, 6):
        m = (dt[sub] >= 0.75) & (dt[sub] <= 3.75)
        p = ls_pred(Ftr[a[sub][m]], dt[sub][m], kk)
        ks[kk] = float(np.linalg.norm(p - Ttr[a[sub][m], k[sub][m], 1:], axis=1).mean())
    kbest = min(ks, key=ks.get)
    print("LS window train errors:", ks, "->", kbest, flush=True)
    av, kv = W.pairs(Tv)
    dtv = Tv[av, kv, 0]
    yv = Tv[av, kv, 1:]
    scene = Mv[av, 0]
    preds = {"kf": Fv[av, L * NH:L * NH + 2] * dtv[:, None],
             f"ls{kbest}": ls_pred(Fv[av], dtv, kbest),
             "ridge": Fv[av, L * NH:L * NH + 2] * dtv[:, None] + design(Fv[av], dtv, mF, sF) @ w}
    errs = {n: np.linalg.norm(p - yv, axis=1) for n, p in preds.items()}
    Hv = Fv[:, :L * NH].reshape(-1, L, NH)
    subsets = {"all": np.ones(len(av), bool), "missed": (Hv[av, 0, 3] < 0.5) | (Hv[av, 1, 3] < 0.5),
               "young": Fv[av, L * NH + 8] <= 3}
    res = {"ridge_lambda": lam, "ls_k": kbest, "ls_train_errors": ks, "arms": {}}
    for n, e in errs.items():
        res["arms"][n] = {}
        for b in W.BINS:
            bm = np.abs(dtv - b) <= 0.25 * b
            res["arms"][n][str(b)] = {s: {"mean": float(e[bm & sm].mean()), "p90": float(np.quantile(e[bm & sm], .9)),
                                          "diff_vs_kf": W.boot_diff(e, errs["kf"], scene, bm & sm)}
                                      for s, sm in subsets.items()}
    json.dump(res, open(out_json, "w"), indent=1)
    for n in errs:
        print(f"{n:8s} " + " ".join(f"{b}s {res['arms'][n][str(b)]['all']['mean']:.2f} ({res['arms'][n][str(b)]['all']['diff_vs_kf'][0]:+.2f} [{res['arms'][n][str(b)]['all']['diff_vs_kf'][1]:+.2f},{res['arms'][n][str(b)]['all']['diff_vs_kf'][2]:+.2f}])" for b in W.BINS))


if __name__ == "__main__":
    main(*sys.argv[1:4])
