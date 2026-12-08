"""Exp C1-4: train the learned target predictor on simulator rollouts (seeds 5000+, disjoint
from the evaluation seeds 1000-1029).

Data: the C1 regimes, patrol and random flight (fast, causal) produce track histories. At
every step, for every located target (fleet-best std < 50 m), the features are computed from
the observation exactly as the planner does (predictors.mlp_features); the labels are the
true displacements at the planner's look-ahead times (truth used only as training labels).
Also writes an offline prediction-error table (CV, OU mean, MLP) on held-out seeds.

    .venv\\Scripts\\python.exe swarmbridge\\experiments\\swarmwm\\c0\\train_c1_mlp.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from sim import Sim, pos_err_std  # noqa: E402
from policies import make, Planner  # noqa: E402
from predictors import (mlp_features, N_HIST, ou_mean_positions, mirror_project,  # noqa: E402
                        MLPPredictor)
from run_c0 import REGIMES  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
OUT = os.path.join(ROOT, "runs", "swarmwm", "c1")
C1_REGIMES = ["M-bscenter", "M-base", "U5", "H-link", "H-dense", "H-fleet3", "NC-perfect-link"]
TAU = Planner("joint").tend


def fleet_best(ob):
    """Same selection as Planner.act (causal branch)."""
    Nt = ob.rx_has.shape[0]
    rx_std = np.where(ob.rx_has, pos_err_std(ob.rx_P), np.inf)
    loc_std = np.where(ob.loc_has, pos_err_std(ob.loc_P), np.inf)
    all_std = np.concatenate([loc_std, rx_std[None]], 0)
    all_m = np.concatenate([ob.loc_m, ob.rx_m[None]], 0)
    best = np.argmin(all_std, 0)
    return all_m[best, np.arange(Nt)], all_std[best, np.arange(Nt)]


def collect(regime, seed, pol_name):
    p = REGIMES[regime]
    sim = Sim(p, seed)
    pol = make(pol_name)
    pol.reset(sim.static)
    hist = None
    X, Y, B = [], [], []
    for t in range(p.T):
        ob = sim.observation()
        bm, bstd = fleet_best(ob)
        if hist is None:
            hist = np.repeat(bm[None, :, 2:], N_HIST, 0)
        feats = mlp_features(p, sim.static, bm, bstd, hist)
        hist = np.concatenate([bm[None, :, 2:], hist[:-1]], 0)
        if t + TAU[-1] <= p.T:
            loc = bstd < 50.0
            if loc.any():
                true = sim.ep._traj[t + TAU]                       # (H, Nt, 2) labels only
                disp = (true - bm[None, :, :2]).transpose(1, 0, 2)  # (Nt, H, 2)
                X.append(feats[loc])
                Y.append(disp[loc].reshape(loc.sum(), -1))
                cv = np.clip(bm[None, :, :2] + TAU[:, None, None] * p.dt * bm[None, :, 2:], 0, p.L)
                ou = mirror_project(ou_mean_positions(bm[:, :2], bm[:, 2:], p.tgt_rho, p.dt, TAU), p,
                                    sim.static.obs_c, sim.static.obs_r)
                B.append(np.stack([(cv - true).transpose(1, 0, 2)[loc], (ou - true).transpose(1, 0, 2)[loc],
                                   np.broadcast_to(bm[None, :, :2], true.shape).transpose(1, 0, 2)[loc]], 0))
        v, m = pol.act(ob)
        sim.step(v, m)
    if not X:
        return None
    return np.concatenate(X), np.concatenate(Y), np.concatenate(B, 1)


def gather(seeds):
    Xs, Ys, Bs, Rs = [], [], [], []
    for rg in C1_REGIMES:
        for s in seeds:
            for pol in ("patrol", "random"):
                out = collect(rg, s, pol)
                if out is None:
                    continue
                X, Y, B = out
                Xs.append(X); Ys.append(Y); Bs.append(B); Rs += [rg] * len(X)
    return np.concatenate(Xs), np.concatenate(Ys), np.concatenate(Bs, 1), np.array(Rs)


def main():
    import torch
    torch.manual_seed(0)
    torch.set_num_threads(4)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    Xtr, Ytr, _, _ = gather(range(5000, 5040))
    Xva, Yva, Bva, Rva = gather(range(5900, 5910))
    print(f"data: train {len(Xtr)}, val {len(Xva)}, {time.time() - t0:.0f} s", flush=True)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    out_scale = 100.0
    net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], 128), torch.nn.ReLU(),
                              torch.nn.Linear(128, 128), torch.nn.ReLU(),
                              torch.nn.Linear(128, Ytr.shape[1]))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
    xt = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(Ytr / out_scale, dtype=torch.float32)
    xv = torch.tensor((Xva - mu) / sd, dtype=torch.float32)
    yv = torch.tensor(Yva / out_scale, dtype=torch.float32)
    best_lv, best_state, best_ep = np.inf, None, -1
    for ep in range(25):
        perm = torch.randperm(len(xt))
        for k in range(0, len(xt), 1024):
            idx = perm[k:k + 1024]
            loss = torch.mean((net(xt[idx]) - yt[idx]) ** 2)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        with torch.no_grad():
            lv = torch.mean((net(xv) - yv) ** 2).item()
        print(f"epoch {ep} val mse {lv:.5f}", flush=True)
        if lv < best_lv:  # early stopping on held-out seeds 5900-5909 (disjoint from evaluation)
            best_lv, best_ep = lv, ep
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    print(f"selected epoch {best_ep} (val mse {best_lv:.5f})", flush=True)
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    W = {f"W{i}": l.weight.detach().numpy().T.astype(np.float64) for i, l in enumerate(lin)}
    W.update({f"b{i}": l.bias.detach().numpy().astype(np.float64) for i, l in enumerate(lin)})
    path = os.path.join(OUT, "c1_mlp.npz")
    np.savez(path, n_layers=len(lin), tau=TAU, mu=mu.astype(np.float64), sd=sd.astype(np.float64),
             out_scale=out_scale, **W)
    # offline prediction error on held-out seeds (numpy inference = what the planner uses)
    mlp = MLPPredictor(path)
    pred = mlp.forward(Xva).reshape(len(Xva), len(TAU), 2)
    true_disp = Yva.reshape(len(Yva), len(TAU), 2)
    err_mlp = np.linalg.norm(np.clip(Bva[2] + pred, 0, 1000.0) - (Bva[2] + true_disp), axis=-1)
    err_cv = np.linalg.norm(Bva[0], axis=-1)
    err_ou = np.linalg.norm(Bva[1], axis=-1)
    table = {"tau": TAU.tolist(), "n_val": int(len(Xva)), "n_train": int(len(Xtr)), "best_epoch": best_ep,
             "rmse": {}}
    for rg in ["all"] + C1_REGIMES:
        m = np.ones(len(Rva), bool) if rg == "all" else Rva == rg
        table["rmse"][rg] = {k: np.sqrt((e[m] ** 2).mean(0)).round(2).tolist()
                             for k, e in (("cv", err_cv), ("ou_mean", err_ou), ("mlp", err_mlp))}
    with open(os.path.join(OUT, "c1_mlp_offline.json"), "w") as f:
        json.dump(table, f, indent=1)
    print(json.dumps(table["rmse"]["all"]))
    print(f"done {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
