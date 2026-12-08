"""W0-lite: learned object-motion predictors vs physical baselines on noisy causal detection tracks (UAV3D).

Task: from a causal track at time t (detection history, KF state, neighbouring tracks of the same UAV), predict the GT
position at t + Delta for every later frame (Delta in seconds on the reconstructed time axis, 0.1-~9 s). Targets are
offsets from the current KF position. Learned models predict a RESIDUAL over the KF constant-velocity forecast
(zero output = KF) and a per-axis Laplace scale (robust to residual label noise).

Arms: hold (current KF position), KF-CV, CA and CT (constant acceleration / constant turn from the last detected
points), LIN (matched linear control, same loss), MLP, GRU (history sequence), OBJ-T (small Transformer over the ego and its K nearest tracks).
Train on train-scene tracks, select nothing on val (fixed epochs), evaluate on val. Metrics per horizon bin
(0.5 / 1 / 2 / 3 / 5 s +- 25 %): mean / median / p90 / p99 error, Laplace NLL, 90 % interval coverage; subsets:
manoeuvring (future GT path turns > 20 deg), missed detection at t or t-1, young tracks (age <= 3). Differences vs KF
with a scene bootstrap CI (the scene is the independent unit).

Usage: python -I train_w0.py <train npz> <val npz> <out dir> [--epochs 8 --seeds 0 1 --arms mlp gru objt]
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

L, NH, NKF, KNB = 6, 5, 11, 8
BINS = (0.5, 1.0, 2.0, 3.0, 5.0)


# ---------------- data ----------------
def load(p):
    d = np.load(p)
    return d["feats"].astype(np.float32), d["nbrs"].astype(np.float32), d["tgts"].astype(np.float32), d["meta"]


def kf_var(F, dt, q=1.5):
    kf = F[:, L * NH:]
    sx, sy, svx, svy, cxv, cyv = kf[:, 2], kf[:, 3], kf[:, 4], kf[:, 5], kf[:, 6], kf[:, 7]
    qq = q ** 2 * dt ** 4 / 4
    return (sx ** 2 + 2 * dt * cxv + dt ** 2 * svx ** 2 + qq, sy ** 2 + 2 * dt * cyv + dt ** 2 * svy ** 2 + qq)


def phys_pred(arm, F, dt):
    """position offset (from the current KF position) predicted at horizon dt by a physical baseline."""
    v = F[:, L * NH:L * NH + 2]
    if arm == "hold":
        return np.zeros_like(v)
    if arm == "kf":
        return v * dt[:, None]
    H = F[:, :L * NH].reshape(-1, L, NH)          # [k] = k-th most recent: dx, dy, age(s), detected, score
    out = v * dt[:, None]
    for i in range(len(F)):
        pts = [(H[i, k, 2], H[i, k, 0], H[i, k, 1]) for k in range(L) if H[i, k, 3] > 0][:3]
        if len(pts) < 3:
            continue
        (a0, x0, y0), (a1, x1, y1), (a2, x2, y2) = pts
        if min(a1 - a0, a2 - a1) < 1e-3:
            continue
        v01 = np.array([x0 - x1, y0 - y1]) / (a1 - a0)          # newer velocity
        v12 = np.array([x1 - x2, y1 - y2]) / (a2 - a1)
        if arm == "ca":
            acc = (v01 - v12) / (0.5 * (a2 - a0))
            out[i] = v[i] * dt[i] + 0.5 * acc * dt[i] ** 2
        elif arm == "ct":
            s0, s1 = np.linalg.norm(v01), np.linalg.norm(v12)
            if s0 < 1.0 or s1 < 1.0:
                continue
            w = math.atan2(v12[0] * v01[1] - v12[1] * v01[0], v12 @ v01) / (0.5 * (a2 - a0))   # turn rate
            w = max(min(w, 0.5), -0.5)
            sp, th = np.linalg.norm(v[i]), math.atan2(v[i, 1], v[i, 0])
            if abs(w) < 1e-3:
                out[i] = v[i] * dt[i]
            else:
                out[i] = sp / w * np.array([math.sin(th + w * dt[i]) - math.sin(th), -math.cos(th + w * dt[i]) + math.cos(th)])
    return out


def pairs(T, rng=None, one_per_anchor=False):
    """(anchor index, future index) pairs with a finite target."""
    ok = np.isfinite(T[:, :, 0])
    if one_per_anchor:
        cnt = ok.sum(1)
        a = np.where(cnt > 0)[0]
        k = np.array([rng.choice(np.where(ok[i])[0]) for i in a])
        return a, k
    a, k = np.where(ok)
    return a, k


# ---------------- models ----------------
def dfeat(dt):
    return torch.stack([dt, dt ** 2 / 5, torch.log(dt + 0.1)], -1)


class Lin(nn.Module):
    """matched LINEAR control: same inputs, same Laplace loss, linear in [F, F*Delta, Delta features]."""
    def __init__(self, nin):
        super().__init__()
        self.f = nn.Linear(2 * nin + 3, 4)

    def forward(self, F, NB, dt):
        return self.f(torch.cat([F, F * dt[:, None], dfeat(dt)], -1))


class MLP(nn.Module):
    def __init__(self, nin, h=128):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(nin + 3, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 4))

    def forward(self, F, NB, dt):
        return self.f(torch.cat([F, dfeat(dt)], -1))


class GRUm(nn.Module):
    def __init__(self, h=64):
        super().__init__()
        self.g = nn.GRU(NH, h, batch_first=True)
        self.head = nn.Sequential(nn.Linear(h + NKF + 3, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 4))

    def forward(self, F, NB, dt):
        H = F[:, :L * NH].reshape(-1, L, NH).flip(1)            # chronological
        _, hN = self.g(H)
        return self.head(torch.cat([hN[0], F[:, L * NH:], dfeat(dt)], -1))


class ObjT(nn.Module):
    def __init__(self, nin, d=64):
        super().__init__()
        self.ego = nn.Linear(nin, d)
        self.nb = nn.Linear(5, d)
        layer = nn.TransformerEncoderLayer(d, 4, 128, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, 2)
        self.head = nn.Sequential(nn.Linear(d + 3, 128), nn.GELU(), nn.Linear(128, 4))

    def forward(self, F, NB, dt):
        tok = torch.cat([self.ego(F)[:, None], self.nb(NB)], 1)
        mask = torch.cat([torch.zeros_like(NB[:, :1, 4], dtype=torch.bool), NB[:, :, 4] < 0.5], 1)
        z = self.enc(tok, src_key_padding_mask=mask)[:, 0]
        return self.head(torch.cat([z, dfeat(dt)], -1))


class ObjT0(ObjT):
    """ablation: OBJ-T with every neighbour token masked (ego token only) -> architecture without neighbour info."""
    def forward(self, F, NB, dt):
        return super().forward(F, NB * 0.0, dt)


class MLPnb(nn.Module):
    """ablation: MLP given the flattened neighbour features (neighbour info without attention)."""
    def __init__(self, nin, h=128):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(nin + 8 * 5 + 3, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 4))

    def forward(self, F, NB, dt):
        return self.f(torch.cat([F, NB.flatten(1), dfeat(dt)], -1))


def make(arm, nin):
    return {"lin": lambda: Lin(nin), "mlp": lambda: MLP(nin), "gru": lambda: GRUm(), "objt": lambda: ObjT(nin),
            "objt0": lambda: ObjT0(nin), "mlpnb": lambda: MLPnb(nin)}[arm]()


def laplace_nll(y, mu, logb):
    return (torch.abs(y - mu) / torch.exp(logb) + logb + math.log(2)).sum(-1)


# ---------------- train / eval ----------------
def run_model(arm, seed, Ftr, NBtr, Ttr, norm, epochs, threads):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(threads)
    mF, sF, mN, sN = norm
    net = make(arm, Ftr.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    steps_per_epoch = None
    sched = None
    for ep in range(epochs):
        a, k = pairs(Ttr, rng, one_per_anchor=True)
        perm = rng.permutation(len(a))
        bs = 512
        if sched is None:
            steps_per_epoch = math.ceil(len(a) / bs)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * steps_per_epoch)
        tot, n = 0.0, 0
        for s in range(steps_per_epoch):
            idx = perm[s * bs:(s + 1) * bs]
            ai, ki = a[idx], k[idx]
            F = torch.from_numpy((Ftr[ai] - mF) / sF)
            NB = torch.from_numpy(NBtr[ai] / sN)
            dt = torch.from_numpy(Ttr[ai, ki, 0])
            y = torch.from_numpy(Ttr[ai, ki, 1:] - Ftr[ai, L * NH:L * NH + 2] * Ttr[ai, ki, :1])   # residual over KF
            out = net(F, NB, dt)
            mu, logb = out[:, :2], out[:, 2:].clamp(-3, 4)
            loss = laplace_nll(y, mu, logb).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot, n = tot + loss.item() * len(idx), n + len(idx)
        print(f"  {arm} s{seed} epoch {ep} nll {tot / n:.3f}", flush=True)
    return net


@torch.no_grad()
def predict_net(net, F, NB, T, a, k, norm):
    mF, sF, mN, sN = norm
    mus, bs = [], []
    for s in range(0, len(a), 8192):
        ai, ki = a[s:s + 8192], k[s:s + 8192]
        out = net(torch.from_numpy((F[ai] - mF) / sF), torch.from_numpy(NB[ai] / sN), torch.from_numpy(T[ai, ki, 0]))
        mus.append(out[:, :2].numpy() + F[ai, L * NH:L * NH + 2] * T[ai, ki, :1])
        bs.append(np.exp(out[:, 2:].clamp(-3, 4).numpy()))
    return np.concatenate(mus), np.concatenate(bs)


def metrics(err, nll, cov, scene, sel):
    e = err[sel]
    if e.size == 0:
        return None
    return {"n": int(e.size), "mean": float(e.mean()), "p50": float(np.median(e)), "p90": float(np.quantile(e, .9)),
            "p99": float(np.quantile(e, .99)), "nll": float(nll[sel].mean()), "cov90": float(cov[sel].mean())}


def boot_diff(err_m, err_b, scene, sel, nboot=2000, seed=0):
    rng = np.random.default_rng(seed)
    sc = scene[sel]
    d = err_m[sel] - err_b[sel]
    us = np.unique(sc)
    S = np.array([d[sc == u].sum() for u in us])
    N = np.array([(sc == u).sum() for u in us])
    est = S.sum() / N.sum()
    bs = []
    for _ in range(nboot):
        i = rng.integers(0, len(us), len(us))
        bs.append(S[i].sum() / N[i].sum())
    return float(est), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train"); ap.add_argument("val"); ap.add_argument("out")
    ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--arms", nargs="+", default=["mlp", "gru", "objt"]); ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    Ftr, NBtr, Ttr, Mtr = load(a.train)
    Fv, NBv, Tv, Mv = load(a.val)
    mF, sF = Ftr.mean(0), Ftr.std(0) + 1e-3
    sN = np.array([20.0, 20.0, 5.0, 5.0, 1.0], np.float32)
    norm = (mF, sF, None, sN)
    av, kv = pairs(Tv)
    dt = Tv[av, kv, 0]
    y = Tv[av, kv, 1:]
    scene = Mv[av, 0]
    # subsets (labels only from GT future path / causal track flags)
    Hv = Fv[:, :L * NH].reshape(-1, L, NH)
    missed = (Hv[av, 0, 3] < 0.5) | (Hv[av, 1, 3] < 0.5)
    young = Fv[av, L * NH + 8] <= 3
    turn = np.zeros(len(av), bool)
    for i, (ai, ki) in enumerate(zip(av, kv)):
        fut = Tv[ai, :ki + 1]
        if ki >= 2:
            d0, d1 = fut[1, 1:] - fut[0, 1:], fut[ki, 1:] - fut[ki - 1, 1:]
            if np.linalg.norm(d0) > 0.5 and np.linalg.norm(d1) > 0.5:
                ang = abs(math.atan2(d0[0] * d1[1] - d0[1] * d1[0], d0 @ d1))
                turn[i] = ang > math.radians(20)
    bins = {b: np.abs(dt - b) <= 0.25 * b for b in BINS}
    subsets = {"all": np.ones(len(av), bool), "turning": turn, "missed": missed, "young": young}
    preds = {}
    vx, vy = kf_var(Fv[av], dt)
    for arm in ("hold", "kf", "ca", "ct"):
        t0 = time.time()
        mu = phys_pred(arm, Fv[av], dt)
        b = np.stack([np.sqrt(vx / 2), np.sqrt(vy / 2)], -1)          # Laplace scale with the KF variance
        preds[arm] = (mu, b, 0.0)
        print(f"{arm}: {time.time() - t0:.0f}s", flush=True)
    for arm in a.arms:
        for seed in a.seeds:
            t0 = time.time()
            net = run_model(arm, seed, Ftr, NBtr, Ttr, norm, a.epochs, a.threads)
            mu, b = predict_net(net, Fv, NBv, Tv, av, kv, norm)
            preds[f"{arm}_s{seed}"] = (mu, b, time.time() - t0)
            torch.save(net.state_dict(), os.path.join(a.out, f"{arm}_s{seed}.pt"))
            print(f"{arm} s{seed}: {time.time() - t0:.0f}s", flush=True)
    res = {"n_val_pairs": int(len(av)), "n_train_anchors": int(len(Ftr)), "arms": {}}
    errs = {}
    for name, (mu, b, tsec) in preds.items():
        err = np.linalg.norm(mu - y, axis=1)
        nll = (np.abs(y - mu) / b + np.log(2 * b)).sum(1)
        cov = np.all(np.abs(y - mu) <= b * math.log(10), axis=1)     # per-axis 90 % Laplace interval
        errs[name] = err
        res["arms"][name] = {"train_s": tsec, "bins": {}}
        for bname, bm in bins.items():
            res["arms"][name]["bins"][str(bname)] = {s: metrics(err, nll, cov, scene, bm & sm) for s, sm in subsets.items()}
    res["vs_kf"] = {}
    for name in errs:
        if name == "kf":
            continue
        res["vs_kf"][name] = {str(bname): {s: boot_diff(errs[name], errs["kf"], scene, bm & sm) for s, sm in subsets.items()}
                              for bname, bm in bins.items()}
    json.dump(res, open(os.path.join(a.out, "w0_results.json"), "w"), indent=1)
    for name in res["arms"]:
        row = " ".join(f"{b}s {res['arms'][name]['bins'][str(b)]['all']['mean']:.2f}/{res['arms'][name]['bins'][str(b)]['all']['p90']:.2f}"
                       for b in BINS)
        print(f"{name:10s} {row}")
    for name, d in res["vs_kf"].items():
        print(f"{name:10s} vs kf mean err diff [CI]: " + " ".join(f"{b}s {d[str(b)]['all'][0]:+.2f}[{d[str(b)]['all'][1]:+.2f},{d[str(b)]['all'][2]:+.2f}]" for b in BINS))


if __name__ == "__main__":
    main()
