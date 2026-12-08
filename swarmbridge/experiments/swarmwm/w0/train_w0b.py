"""W0-lite round 2 (review of 4d9add81): matched relational controls and calibration on reserved train scenes.

1. Relational controls, same inputs / loss / recipe as OBJ-T (train_w0.py), parameter counts reported:
     dsets  : Deep Sets - shared MLP per neighbour token, masked mean+max pooling, concat with ego embedding;
     gnn    : 2 rounds of ego<->neighbour message passing with edge MLPs on (ego, neighbour, relative position);
     objt   : the W0-lite OBJ-T (reference, retrained here under the same split);
     objt_s : smaller OBJ-T (d = 40) as a parameter-matched attention control for the smaller set models.
2. Calibration with data NOT used for fitting: the models are trained on 120 train scenes; 20 train scenes (every 7th
   scene id) are reserved. Per horizon bin, one multiplicative factor on the Laplace scale b is fitted on the reserved
   scenes so that the per-axis 90% interval covers 90% (bisection on the empirical coverage). Calibrated coverage is
   then reported on val, overall and by horizon, track age, missed detection and manoeuvre.
Usage: python -I train_w0b.py <train npz> <val npz> <out dir> [--arms dsets gnn objt objt_s --seeds 0 1 --epochs 8]
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_w0 as W  # noqa: E402

L, NH, NKF = W.L, W.NH, W.NKF
SN = np.array([20.0, 20.0, 5.0, 5.0, 1.0], np.float32)


class DSets(nn.Module):
    def __init__(self, nin, d=64):
        super().__init__()
        self.ego = nn.Sequential(nn.Linear(nin, d), nn.GELU())
        self.phi = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.head = nn.Sequential(nn.Linear(3 * d + 3, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 4))

    def forward(self, F, NB, dt):
        m = NB[:, :, 4:5]
        h = self.phi(NB) * m
        mean = h.sum(1) / m.sum(1).clamp(min=1.0)
        mx = (h - 1e4 * (1 - m)).max(1).values * (m.sum(1) > 0).float()
        return self.head(torch.cat([self.ego(F), mean, mx, W.dfeat(dt)], -1))


class GNN(nn.Module):
    def __init__(self, nin, d=64, rounds=2):
        super().__init__()
        self.ego = nn.Linear(nin, d)
        self.nb = nn.Linear(5, d)
        self.edge = nn.ModuleList([nn.Sequential(nn.Linear(2 * d + 2, d), nn.GELU(), nn.Linear(d, d)) for _ in range(rounds)])
        self.up_e = nn.ModuleList([nn.GRUCell(d, d) for _ in range(rounds)])
        self.up_n = nn.ModuleList([nn.Sequential(nn.Linear(2 * d, d), nn.GELU()) for _ in range(rounds)])
        self.head = nn.Sequential(nn.Linear(d + 3, 128), nn.GELU(), nn.Linear(128, 4))

    def forward(self, F, NB, dt):
        m = NB[:, :, 4:5]
        rel = NB[:, :, :2]
        e = self.ego(F)
        n = self.nb(NB)
        for E, UE, UN in zip(self.edge, self.up_e, self.up_n):
            eb = e[:, None].expand_as(n)
            msg = E(torch.cat([n, eb, rel], -1)) * m                      # neighbour -> ego messages
            agg = msg.sum(1) / m.sum(1).clamp(min=1.0)
            n = n + UN(torch.cat([n, eb], -1)) * m                          # ego -> neighbour update
            e = UE(agg, e)
        return self.head(torch.cat([e, W.dfeat(dt)], -1))


def make(arm, nin):
    if arm == "dsets":
        return DSets(nin)
    if arm == "gnn":
        return GNN(nin)
    if arm == "objt":
        return W.ObjT(nin)
    if arm == "objt_s":
        return W.ObjT(nin, d=40)
    return W.make(arm, nin)


def nparams(net):
    return int(sum(p.numel() for p in net.parameters()))


def train(arm, seed, F, NB, T, mF, sF, epochs, dev):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = make(arm, F.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = None
    Ft = torch.from_numpy((F - mF) / sF).to(dev)
    Nt = torch.from_numpy(NB / SN).to(dev)
    for ep in range(epochs):
        a, k = W.pairs(T, rng, one_per_anchor=True)
        perm = rng.permutation(len(a))
        bs = 512
        spe = math.ceil(len(a) / bs)
        if sched is None:
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * spe)
        dtall = torch.from_numpy(T[a, k, 0]).to(dev)
        yall = torch.from_numpy(T[a, k, 1:] - F[a, L * NH:L * NH + 2] * T[a, k, :1]).to(dev)
        at = torch.from_numpy(a).to(dev)
        tot, n = 0.0, 0
        for s in range(spe):
            idx = torch.from_numpy(perm[s * bs:(s + 1) * bs]).to(dev)
            ai = at[idx]
            out = net(Ft[ai], Nt[ai], dtall[idx])
            loss = W.laplace_nll(yall[idx], out[:, :2], out[:, 2:].clamp(-3, 4)).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot, n = tot + loss.item() * len(idx), n + len(idx)
        print(f"  {arm} s{seed} epoch {ep} nll {tot / n:.3f}", flush=True)
    return net


@torch.no_grad()
def predict(net, F, NB, T, a, k, mF, sF, dev):
    mus, bs = [], []
    for s in range(0, len(a), 16384):
        ai, ki = a[s:s + 16384], k[s:s + 16384]
        out = net(torch.from_numpy((F[ai] - mF) / sF).to(dev), torch.from_numpy(NB[ai] / SN).to(dev),
                  torch.from_numpy(T[ai, ki, 0]).to(dev)).cpu()
        mus.append(out[:, :2].numpy() + F[ai, L * NH:L * NH + 2] * T[ai, ki, :1])
        bs.append(np.exp(out[:, 2:].clamp(-3, 4).numpy()))
    return np.concatenate(mus), np.concatenate(bs)


def coverage(y, mu, b, s=1.0):
    return np.all(np.abs(y - mu) <= s * b * math.log(10), axis=1)


def fit_scale(y, mu, b, target=0.9):
    lo, hi = 0.2, 10.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if coverage(y, mu, b, mid).mean() < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def turning(T, a, k):
    out = np.zeros(len(a), bool)
    for i, (ai, ki) in enumerate(zip(a, k)):
        if ki >= 2:
            fut = T[ai, :ki + 1]
            d0, d1 = fut[1, 1:] - fut[0, 1:], fut[ki, 1:] - fut[ki - 1, 1:]
            if np.linalg.norm(d0) > 0.5 and np.linalg.norm(d1) > 0.5:
                out[i] = abs(math.atan2(d0[0] * d1[1] - d0[1] * d1[0], d0 @ d1)) > math.radians(20)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train"); ap.add_argument("val"); ap.add_argument("out")
    ap.add_argument("--arms", nargs="+", default=["dsets", "gnn", "objt", "objt_s"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1]); ap.add_argument("--epochs", type=int, default=8)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", dev, flush=True)
    os.makedirs(a.out, exist_ok=True)
    Ftr, NBtr, Ttr, Mtr = W.load(a.train)
    Fv, NBv, Tv, Mv = W.load(a.val)
    res_scenes = np.unique(Mtr[:, 0])[::7]
    held = np.isin(Mtr[:, 0], res_scenes)
    fit = ~held
    mF, sF = Ftr[fit].mean(0), Ftr[fit].std(0) + 1e-3
    print(f"train scenes {len(np.unique(Mtr[fit, 0]))}, reserved {len(res_scenes)}", flush=True)
    av, kv = W.pairs(Tv)
    dt, y, scene = Tv[av, kv, 0], Tv[av, kv, 1:], Mv[av, 0]
    ah, kh = W.pairs(Ttr[held])
    Fh, NBh, Th = Ftr[held], NBtr[held], Ttr[held]
    dth, yh = Th[ah, kh, 0], Th[ah, kh, 1:]
    Hv = Fv[:, :L * NH].reshape(-1, L, NH)
    subsets = {"all": np.ones(len(av), bool), "missed": (Hv[av, 0, 3] < 0.5) | (Hv[av, 1, 3] < 0.5),
               "young": Fv[av, L * NH + 8] <= 3, "turning": turning(Tv, av, kv)}
    bins = {b: np.abs(dt - b) <= 0.25 * b for b in W.BINS}
    binsh = {b: np.abs(dth - b) <= 0.25 * b for b in W.BINS}
    kf = Fv[av, L * NH:L * NH + 2] * dt[:, None]
    e_kf = np.linalg.norm(kf - y, axis=1)
    res = {"device": dev, "reserved_train_scenes": res_scenes.tolist(), "arms": {}}
    errs = {}
    for arm in a.arms:
        for seed in a.seeds:
            t0 = time.time()
            net = train(arm, seed, Ftr[fit], NBtr[fit], Ttr[fit], mF, sF, a.epochs, dev)
            net.eval()
            torch.save(net.state_dict(), os.path.join(a.out, f"{arm}_s{seed}.pt"))
            mu, b = predict(net, Fv, NBv, Tv, av, kv, mF, sF, dev)
            muh, bh = predict(net, Fh, NBh, Th, ah, kh, mF, sF, dev)
            scales = {str(bb): (fit_scale(yh[m], muh[m], bh[m]) if m.sum() >= 50 else 1.0) for bb, m in binsh.items()}
            e = np.linalg.norm(mu - y, axis=1)
            name = f"{arm}_s{seed}"
            errs[name] = e
            r = {"params": nparams(net), "train_s": time.time() - t0, "scale_per_bin": scales, "bins": {}}
            for bb, m in bins.items():
                s = scales[str(bb)]
                r["bins"][str(bb)] = {}
                for sub, sm in subsets.items():
                    sel = m & sm
                    if sel.sum() == 0:
                        continue
                    r["bins"][str(bb)][sub] = {"n": int(sel.sum()), "mean": float(e[sel].mean()),
                                               "p90": float(np.quantile(e[sel], .9)),
                                               "diff_vs_kf": W.boot_diff(e, e_kf, scene, sel),
                                               "cov90_raw": float(coverage(y[sel], mu[sel], b[sel]).mean()),
                                               "cov90_cal": float(coverage(y[sel], mu[sel], b[sel], s).mean())}
            res["arms"][name] = r
            print(f"{name} params {r['params']} " + " ".join(f"{bb}s {r['bins'][str(bb)]['all']['mean']:.2f} cov {r['bins'][str(bb)]['all']['cov90_raw']:.2f}->{r['bins'][str(bb)]['all']['cov90_cal']:.2f}" for bb in W.BINS) + f" ({time.time() - t0:.0f}s)", flush=True)
            json.dump(res, open(os.path.join(a.out, "w0b_results.json"), "w"), indent=1)
    # paired differences vs the retrained OBJ-T of the same seed
    for name, e in errs.items():
        ref = "objt_s" + name.rsplit("_s", 1)[1]
        if ref in errs and ref != name:
            res["arms"][name]["diff_vs_objt"] = {str(bb): W.boot_diff(e, errs[ref], scene, m) for bb, m in bins.items()}
    json.dump(res, open(os.path.join(a.out, "w0b_results.json"), "w"), indent=1)
    for name in res["arms"]:
        d = res["arms"][name].get("diff_vs_objt")
        if d:
            print(f"{name} vs objt: " + " ".join(f"{bb}s {d[str(bb)][0]:+.2f} [{d[str(bb)][1]:+.2f},{d[str(bb)][2]:+.2f}]" for bb in W.BINS))


if __name__ == "__main__":
    main()
