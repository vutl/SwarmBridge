"""W0-X: does cross-UAV context (tracks received from the other UAVs) improve the learned object-set predictor?

Communication-dependency test on real UAV3D tracks (A1 protocol: no comm / ideal / delay / loss), val only.
Arms (same anchors, same val pairs, scene-bootstrap CIs; the model and training recipe are OBJ-T from train_w0.py):
  kf             : ego KF-CV (reference);
  fuse-dD        : classical fusion baseline: ego KF state averaged (equal weight) with every fleet track within
                   2 m at delay D (position and velocity), then CV extrapolation. Uses only what the message carries;
  own            : OBJ-T with own-view neighbours only (no communication; reproduces W0-lite OBJ-T);
  fleet-dD       : OBJ-T with own + fleet tokens received D frames late (D = 0 ideal, 1, 2), extrapolated by the
                   receiver; token features (dx, dy, vx, vy, age_s, is_fleet, mask);
  fleet-d1-loss30: as fleet-d1, each (source UAV -> receiver, frame) message lost with probability 0.3 (train and
                   eval, fixed hash so every arm sees the same losses);
  fleet-d0-ctx   : DIAGNOSTIC: fleet-d0 with tokens of the SAME physical car (GT id) masked in train and eval, i.e.
                   cross-UAV context without a second measurement of the ego car. Not a deployable arm.
Usage: python -I train_fleet.py <train fleet npz> <val fleet npz> <out dir> [--arms ... --seeds 0 --epochs 8]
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

L, NH = W.L, W.NH
SN = np.array([20.0, 20.0, 5.0, 5.0, 1.0, 1.0, 1.0], np.float32)


def load(p):
    d = np.load(p)
    return {k: d[k] for k in ("feats", "nbrs", "fnb", "fsrc", "fgid", "tgts", "meta")}


def lost(meta, fsrc, p):
    """deterministic loss mask (N, K) per (scene, receiver UAV, frame, source UAV) message."""
    key = (meta[:, 0:1] * 1000003 + meta[:, 1:2] * 7919 + meta[:, 3:4] * 104729).astype(np.int64) * 11 + fsrc.astype(np.int64)
    u = np.modf(np.abs(np.sin(key * 12.9898 + 78.233)) * 43758.5453)[0]
    return u < p


def tokens(d, cond):
    """(N, 8 + 8, 7) tokens for a condition."""
    N = len(d["feats"])
    own = np.zeros((N, 8, 7), np.float32)
    own[:, :, :4] = d["nbrs"][:, :, :4]
    own[:, :, 6] = d["nbrs"][:, :, 4]
    fl = np.zeros((N, 8, 7), np.float32)
    if cond != "own":
        D = int(cond.split("-d")[1][0])
        f = d["fnb"][:, D]
        fl[:, :, :5] = f[:, :, :5]
        fl[:, :, 5] = 1.0
        mask = f[:, :, 5] > 0
        if cond.endswith("loss30"):
            mask &= ~lost(d["meta"], d["fsrc"][:, D], 0.3)
        if cond.endswith("ctx"):
            mask &= d["fgid"][:, D] != d["meta"][:, 4:5]
        fl[:, :, 6] = mask
        fl[~mask] = 0.0
    return np.concatenate([own, fl], 1)


class ObjTF(nn.Module):
    def __init__(self, nin, d=64):
        super().__init__()
        self.ego = nn.Linear(nin, d)
        self.nb = nn.Linear(7, d)
        layer = nn.TransformerEncoderLayer(d, 4, 128, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, 2)
        self.head = nn.Sequential(nn.Linear(d + 3, 128), nn.GELU(), nn.Linear(128, 4))

    def forward(self, F, NB, dt):
        tok = torch.cat([self.ego(F)[:, None], self.nb(NB)], 1)
        mask = torch.cat([torch.zeros_like(NB[:, :1, 6], dtype=torch.bool), NB[:, :, 6] < 0.5], 1)
        z = self.enc(tok, src_key_padding_mask=mask)[:, 0]
        return self.head(torch.cat([z, W.dfeat(dt)], -1))


def train(seed, F, NB, T, mF, sF, epochs, threads):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(threads)
    net = ObjTF(F.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = None
    for ep in range(epochs):
        a, k = W.pairs(T, rng, one_per_anchor=True)
        perm = rng.permutation(len(a))
        bs = 512
        spe = math.ceil(len(a) / bs)
        if sched is None:
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * spe)
        tot, n = 0.0, 0
        for s in range(spe):
            idx = perm[s * bs:(s + 1) * bs]
            ai, ki = a[idx], k[idx]
            y = torch.from_numpy(T[ai, ki, 1:] - F[ai, L * NH:L * NH + 2] * T[ai, ki, :1])
            out = net(torch.from_numpy((F[ai] - mF) / sF), torch.from_numpy(NB[ai] / SN), torch.from_numpy(T[ai, ki, 0]))
            loss = W.laplace_nll(y, out[:, :2], out[:, 2:].clamp(-3, 4)).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot, n = tot + loss.item() * len(idx), n + len(idx)
        print(f"   epoch {ep} nll {tot / n:.3f}", flush=True)
    return net


@torch.no_grad()
def predict(net, F, NB, T, a, k, mF, sF):
    mus = []
    for s in range(0, len(a), 8192):
        ai, ki = a[s:s + 8192], k[s:s + 8192]
        out = net(torch.from_numpy((F[ai] - mF) / sF), torch.from_numpy(NB[ai] / SN), torch.from_numpy(T[ai, ki, 0]))
        mus.append(out[:, :2].numpy() + F[ai, L * NH:L * NH + 2] * T[ai, ki, :1])
    return np.concatenate(mus)


def fuse(d, D, a, dt, gate=2.0):
    """equal-weight fusion of the ego KF state with fleet tracks within `gate` m (delay D), CV extrapolation."""
    f = d["fnb"][a, D]
    near = (f[:, :, 5] > 0) & (np.linalg.norm(f[:, :, :2], axis=2) < gate)
    n = near.sum(1, keepdims=True) + 1.0
    p = (f[:, :, :2] * near[..., None]).sum(1) / n
    v = (d["feats"][a, L * NH:L * NH + 2] + (f[:, :, 2:4] * near[..., None]).sum(1)) / n
    return p + v * dt[:, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train"); ap.add_argument("val"); ap.add_argument("out")
    ap.add_argument("--arms", nargs="+", default=["own", "fleet-d0", "fleet-d1", "fleet-d2", "fleet-d1-loss30", "fleet-d0-ctx"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0]); ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tr, va = load(a.train), load(a.val)
    mF, sF = tr["feats"].mean(0), tr["feats"].std(0) + 1e-3
    av, kv = W.pairs(va["tgts"])
    dt = va["tgts"][av, kv, 0]
    y = va["tgts"][av, kv, 1:]
    scene = va["meta"][av, 0]
    Hv = va["feats"][:, :L * NH].reshape(-1, L, NH)
    subsets = {"all": np.ones(len(av), bool), "missed": (Hv[av, 0, 3] < 0.5) | (Hv[av, 1, 3] < 0.5),
               "young": va["feats"][av, L * NH + 8] <= 3}
    bins = {b: np.abs(dt - b) <= 0.25 * b for b in W.BINS}
    preds = {"kf": va["feats"][av, L * NH:L * NH + 2] * dt[:, None]}
    for D in (0, 1, 2):
        preds[f"fuse-d{D}"] = fuse(va, D, av, dt)
    # message size: confirmed tracks per UAV-frame (anchors per (scene, uav, frame) is a lower bound on the list)
    _, cnt = np.unique(va["meta"][:, [0, 1, 3]], axis=0, return_counts=True)
    res = {"n_val_pairs": int(len(av)), "tracks_per_uav_frame_mean": float(cnt.mean()), "arms": {}}
    for arm in a.arms:
        NBtr, NBv = tokens(tr, arm), tokens(va, arm)
        for seed in a.seeds:
            t0 = time.time()
            print(f"{arm} s{seed}", flush=True)
            net = train(seed, tr["feats"], NBtr, tr["tgts"], mF, sF, a.epochs, a.threads)
            preds[f"{arm}_s{seed}"] = predict(net, va["feats"], NBv, va["tgts"], av, kv, mF, sF)
            torch.save(net.state_dict(), os.path.join(a.out, f"{arm}_s{seed}.pt"))
            print(f"{arm} s{seed}: {time.time() - t0:.0f}s", flush=True)
        del NBtr, NBv
    errs = {n: np.linalg.norm(p - y, axis=1) for n, p in preds.items()}
    for n, e in errs.items():
        res["arms"][n] = {}
        for b, bm in bins.items():
            res["arms"][n][str(b)] = {}
            for s, sm in subsets.items():
                r = {"mean": float(e[bm & sm].mean()), "p90": float(np.quantile(e[bm & sm], .9)),
                     "diff_vs_kf": W.boot_diff(e, errs["kf"], scene, bm & sm)}
                ref = "own_s" + n.rsplit("_s", 1)[1] if "_s" in n else "own_s%d" % a.seeds[0]
                if ref in errs and n != ref:
                    if True:
                        r["diff_vs_own"] = W.boot_diff(e, errs[ref], scene, bm & sm)
                res["arms"][n][str(b)][s] = r
    json.dump(res, open(os.path.join(a.out, "fleet_results.json"), "w"), indent=1)
    for n in errs:
        row = " ".join(f"{b}s {res['arms'][n][str(b)]['all']['mean']:.2f}" for b in W.BINS)
        dv = res["arms"][n]["3.0"]["all"].get("diff_vs_own")  # vs own of the same seed
        print(f"{n:18s} {row}" + (f" | vs own @3s {dv[0]:+.2f} [{dv[1]:+.2f},{dv[2]:+.2f}]" if dv else ""))


if __name__ == "__main__":
    main()
