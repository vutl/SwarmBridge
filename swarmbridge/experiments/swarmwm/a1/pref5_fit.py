"""A-D: fit M1 / M2 on the transition training data and evaluate transition quality (pre-registration
2026-12-15_cisdm/pref-transition-prereg.md sections 2 and 4).

fit:  M1 counts over every training row (accumulated file by file); M2 = MLP 13 -> 64 -> 64 -> 1 (SiLU, Bernoulli),
      trained on a seeded subsample of 80,000 rows per training point, episode-grouped 10% early-stopping split
      (episodes with ep % 10 == 0), inputs normalised on the training rows. CPU torch.
eval: on the test split (seeds 16M): one-step NLL / Brier / ECE of rho for C0, M1, M2 per test set (in-distribution
      policies on training points; held-out policies on training points; held-out regimes R5b1 / R5b16; held-out
      mirror hazards (0.03, 0.12)); per point; R3 regime-input ablation for M2; and filter-level metrics from a second
      simulation pass with eval filters (log belief mass on the true w, receiver-move predictive log likelihood).
Outputs: runs/swarmwm/a1/pref5/{m1.json, m2.npz, fit.json, transition_eval.json}.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pref4 as P4  # noqa: E402
import pref5 as P5  # noqa: E402
import pref5_data as PD  # noqa: E402
import pref_step0d as D  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
RES = os.path.join(ROOT, "runs", "swarmwm", "a1", "pref5")
SUB = 80_000


def train_files():
    return sorted(glob.glob(os.path.join(PD.OUT, "train", "*.npz")))


def fit_m1(files, alpha=20.0):
    m = P5.M1(alpha)
    acc = [dict(), dict(), dict()]
    for f in files:
        d = np.load(f)
        X, y = d["X"].astype(np.float64), d["y"].astype(float)
        for lev, K_ in enumerate(m._keys(X, m.tbin)):
            u, inv = np.unique(K_, axis=0, return_inverse=True)
            inv = inv.ravel()
            n = np.bincount(inv, minlength=len(u))
            n1 = np.bincount(inv, weights=y, minlength=len(u))
            for r, a, b in zip(map(tuple, u.tolist()), n1, n):
                o = acc[lev].get(r, (0.0, 0.0))
                acc[lev][r] = (o[0] + float(a), o[1] + float(b))
    m.tabs = acc
    return m


def fit_m2(files, seed=0, hidden=64, epochs=40, patience=4, lr=1e-3, batch=4096):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(int(os.environ.get("FIT_THREADS", "4")))
    g = np.random.default_rng(seed)
    Xs, ys, va = [], [], []
    for f in files:
        d = np.load(f)
        idx = g.choice(len(d["y"]), min(SUB, len(d["y"])), replace=False)
        Xs.append(d["X"][idx])
        ys.append(d["y"][idx])
        va.append(d["ep"][idx] % 10 == 0)
    X, y, va = np.concatenate(Xs).astype(np.float32), np.concatenate(ys).astype(np.float32), np.concatenate(va)
    mu, sd = X[~va].mean(0), X[~va].std(0) + 1e-6
    Xn = (X - mu) / sd
    Xt, yt = torch.tensor(Xn[~va]), torch.tensor(y[~va])
    Xv, yv = torch.tensor(Xn[va]), torch.tensor(y[va])
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, hidden),
                              torch.nn.SiLU(), torch.nn.Linear(hidden, 1))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    lossf = torch.nn.BCEWithLogitsLoss()
    best, best_state, bad, hist = np.inf, None, 0, []
    for ep in range(epochs):
        perm = torch.randperm(len(yt))
        net.train()
        for i in range(0, len(perm), batch):
            j = perm[i:i + batch]
            opt.zero_grad()
            loss = lossf(net(Xt[j])[:, 0], yt[j])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(lossf(net(Xv)[:, 0], yv))
        hist.append(vl)
        if vl < best - 1e-6:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    lins = [m for m in net if isinstance(m, torch.nn.Linear)]
    weights = [(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy()) for m in lins]
    info = dict(n_train=int((~va).sum()), n_val=int(va.sum()), val_nll=best, hist=hist, epochs=len(hist))
    return P5.M2(weights, mu, sd), info


def save_m2(m, path):
    kw = {f"W{i}": W for i, (W, _) in enumerate(m.Ws)}
    kw.update({f"b{i}": b for i, (_, b) in enumerate(m.Ws)})
    np.savez(path, n_layers=len(m.Ws), mu=m.mu, sd=m.sd, **kw)


def load_models():
    m1 = P5.M1.from_state(json.load(open(os.path.join(RES, "m1.json"))))
    m2 = P5.M2.load(os.path.join(RES, "m2.npz"))
    return m1, m2


# ------------------------------------------------------------------ evaluation
def metrics(p, y, nb=10):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    nll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    brier = float(np.mean((p - y) ** 2))
    edges = np.quantile(p, np.linspace(0, 1, nb + 1))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, nb - 1)
    ece = float(sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in range(nb) if (b == k).any()))
    return dict(nll=nll, brier=brier, ece=ece, rate=float(y.mean()), mean_p=float(p.mean()), n=int(len(y)))


def test_set(pkey_, fam):
    if "R5b1_" in pkey_ or "R5b16_" in pkey_:
        return "heldout_regime"
    if pkey_.startswith("hx0.03_hy0.12"):
        return "heldout_mirror"
    return "indist" if PD.FAMS[fam] in PD.TRAIN_FAMS else "heldout_policy"


def eval_rows(models, reg_mean):
    """one-step metrics per (test set, model), per (point, model), R3 regime-input ablation of M2."""
    agg, per_point = {}, {}
    r3 = dict(p=[], p_abl=[], y=[])
    for f in sorted(glob.glob(os.path.join(PD.OUT, "test", "*.npz"))):
        d = np.load(f)
        pk = str(d["point"])
        X, y = d["X"].astype(np.float64), d["y"].astype(float)
        preds = {n: m.rho(X) for n, m in models.items()}
        sets = np.array([test_set(pk, fa) for fa in range(len(PD.FAMS))])[d["fam"]]
        for s in np.unique(sets):
            msk = sets == s
            for n, p in preds.items():
                agg.setdefault((s, n), dict(p=[], y=[]))
                agg[(s, n)]["p"].append(p[msk])
                agg[(s, n)]["y"].append(y[msk])
        per_point[pk] = {n: metrics(p, y) for n, p in preds.items()}
        if "_R3_" in pk and "M2" in models:
            Xa = X.copy()
            Xa[:, 9:12] = reg_mean
            r3["p"].append(preds["M2"])
            r3["p_abl"].append(models["M2"].rho(Xa))
            r3["y"].append(y)
    out = {f"{s}|{n}": metrics(np.concatenate(v["p"]), np.concatenate(v["y"])) for (s, n), v in agg.items()}
    r3o = None
    if r3["y"]:
        yy = np.concatenate(r3["y"])
        r3o = dict(full=metrics(np.concatenate(r3["p"]), yy), regime_ablated=metrics(np.concatenate(r3["p_abl"]), yy))
    return out, per_point, r3o


def filter_job(args):
    pt, fam = args
    m1, m2 = load_models()
    models = {"C0": P5.Hazard(), "M1": m1, "M2": m2}
    tuned = json.load(open(os.path.join(ROOT, "runs", "swarmwm", "a1", "pref", "step0d_pilot.json")))["tuned"]
    tp = PD.tuned_for(pt, tuned)
    prm = PD.params(fam, tp, np.random.default_rng(0))[0]
    hz, K, reg, eps = pt
    data = P4.make_data(16_000_000 + np.arange(100), hz[0], hz[1], reg, eps)
    names = list(models)
    o = P5.simulate5(data, D.SIM_ARM.get(fam, fam), prm, K, record_w=True, eval_models=[models[n] for n in names])
    w = o["wrec"]
    pwe = np.log(np.maximum(w["pw_eval"], 1e-12))                       # (T - 1, M, E, N, 2)
    return D.pkey(pt), fam, {n: dict(log_pw=float(pwe[:, i].mean()), pw=float(w["pw_eval"][:, i].mean()),
                                     move_ll=float(w["ll_eval"][:, i].mean())) for i, n in enumerate(names)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["fit", "eval", "all"], default="all")
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    files = train_files()
    if a.stage in ("fit", "all"):
        t0 = time.time()
        m1 = fit_m1(files)
        json.dump(m1.state(), open(os.path.join(RES, "m1.json"), "w"))
        m2, info = fit_m2(files)
        save_m2(m2, os.path.join(RES, "m2.npz"))
        info.update(n_files=len(files), m1_cells=[len(t) for t in m1.tabs], wall_s=time.time() - t0)
        json.dump(info, open(os.path.join(RES, "fit.json"), "w"), indent=1)
        print("fit", {k: v for k, v in info.items() if k != "hist"}, flush=True)
    if a.stage in ("eval", "all"):
        m1, m2 = load_models()
        reg_mean = np.concatenate([np.load(f)["X"][::50, 9:12] for f in files]).mean(0)
        models = {"C0": P5.Hazard(), "M1": m1, "M2": m2}
        t0 = time.time()
        sets, per_point, r3 = eval_rows(models, reg_mean)
        print("one-step done", round(time.time() - t0), flush=True)
        jobs = [(pt, fam) for pt in PD.points("test") for fam in PD.FAMS]
        filt = {}
        with Pool(a.procs) as pool:
            for pk, fam, r in pool.imap_unordered(filter_job, jobs):
                filt.setdefault(pk, {})[fam] = r
        fsets = {}
        for pk, d in filt.items():
            for fam, r in d.items():
                s = test_set(pk, PD.FAMS.index(fam))
                for n, v in r.items():
                    fsets.setdefault(f"{s}|{n}", []).append(v)
        fsum = {k: {m: float(np.mean([x[m] for x in v])) for m in v[0]} for k, v in fsets.items()}
        json.dump(dict(design="2026-12-15_cisdm/pref-transition-prereg.md s4", one_step=sets,
                       one_step_per_point=per_point, r3_ablation=r3, filter_sets=fsum, filter_per_point=filt,
                       train_regime_mean=reg_mean.tolist(), wall_s=time.time() - t0),
                  open(os.path.join(RES, "transition_eval.json"), "w"), indent=1)
        print("eval done", flush=True)


if __name__ == "__main__":
    main()
