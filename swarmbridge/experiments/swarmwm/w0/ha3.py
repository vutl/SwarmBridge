"""H-A3 sufficiency / headroom test on UAV3D val tracks (review R3 + R1 addendum).

A sender (one UAV's causal tracker) sends one object message at t; it reaches the receiver after an age a drawn from
a regime density; the receiver extrapolates linearly: x_hat(t+a) = p + v a. Message = 4 numbers (p, v), uniformly
quantised (position over 1024 m with b_p bits per axis, velocity over +-20 m/s with b_v bits per axis); random grid
phase per anchor (equivalent to quantising an absolute position at an arbitrary place).

Content arms at EQUAL bits:
  A3-0  current state: the KF posterior (p, v);
  A3-1  learned, link-unaware: (p, v) fitted to the learned predictor over a short horizon (0.1-1 s);
  A3-2  learned, fixed mean delay: p = learned(0.1 s), v such that p + v a_mean = learned(a_mean);
  A3-3  learned, delay-distribution-aware: (p, v) = weighted least squares of p + v a to learned(a) over the regime
        density (the "delay-weighted" content);
  CEIL  receiver has the learned predictor itself, unquantised (best use of the sender's information).
Sufficiency check: with a LINEAR model (KF), A3-3 reduces exactly to A3-0, so any A3-3 gain comes from the learned
model's extra information / nonlinearity. Part 2: bit split sweep for the KF message at fixed total bits (delay-
weighted rate allocation: how much the optimal p/v split moves with the regime, and what it is worth).

Evaluation on the actual future frames: each anchor gets weights w(a) proportional to the regime density at its
future frame offsets (normalised per anchor). Scene bootstrap CIs (scene = independent unit).
Usage: python -I ha3.py <train npz (for normalisation)> <val npz> <model .pt> <arm: gru|mlp|objt> <out json>
"""
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_w0 as W  # noqa: E402

REGIMES = {"short U[0.2,1]": (0.2, 1.0, "u"), "medium U[0.5,3]": (0.5, 3.0, "u"), "long U[1,5]": (1.0, 5.0, "u"),
           "heavy exp(1.5)<=5": (0.1, 5.0, "e")}
AGRID = np.linspace(0.1, 5.0, 50)


def dens(a, lo, hi, kind):
    if kind == "u":
        return ((a >= lo) & (a <= hi)).astype(float)
    return np.where((a >= lo) & (a <= hi), np.exp(-a / 1.5), 0.0)


def quant(x, lo, hi, bits, phase):
    step = (hi - lo) / 2 ** bits
    return np.round((x - lo) / step - phase) * step + lo + phase * step


@torch.no_grad()
def learned_grid(net, F, NB, norm, grid):
    """learned position offset prediction for every anchor at every age in grid: (N, G, 2)."""
    mF, sF, _, sN = norm
    out = np.zeros((len(F), len(grid), 2), np.float32)
    for s in range(0, len(F), 4096):
        Fb = torch.from_numpy((F[s:s + 4096] - mF) / sF)
        Nb = torch.from_numpy(NB[s:s + 4096] / sN)
        v = F[s:s + 4096, W.L * W.NH:W.L * W.NH + 2]
        for g, a in enumerate(grid):
            dt = torch.full((len(Fb),), float(a))
            out[s:s + 4096, g] = net(Fb, Nb, dt)[:, :2].numpy() + v * a
    return out


def wls_pv(pred, a, w):
    """p, v minimising sum_a w(a) |p + v a - pred(a)|^2 (per anchor). pred (N,G,2), a (G,), w (G,)."""
    W_ = w / w.sum()
    am, aa = (W_ * a).sum(), (W_ * a * a).sum()
    pm = (W_[None, :, None] * pred).sum(1)
    pa = (W_[None, :, None] * a[None, :, None] * pred).sum(1)
    var = aa - am ** 2
    v = (pa - am * pm) / max(var, 1e-9)
    return pm - v * am, v


def main(train_npz, val_npz, model_pt, arm, out_json):
    Ftr, _, _, _ = W.load(train_npz)
    F, NB, T, M = W.load(val_npz)
    mF, sF = Ftr.mean(0), Ftr.std(0) + 1e-3
    sN = np.array([20.0, 20.0, 5.0, 5.0, 1.0], np.float32)
    norm = (mF, sF, None, sN)
    net = W.make(arm, F.shape[1])
    net.load_state_dict(torch.load(model_pt))
    net.eval()
    torch.set_num_threads(6)
    G = learned_grid(net, F, NB, norm, AGRID)                     # (N, G, 2)
    v_kf = F[:, W.L * W.NH:W.L * W.NH + 2]
    rng = np.random.default_rng(0)
    phase = rng.random((len(F), 4))
    scene = M[:, 0]
    res = {"model": os.path.basename(model_pt), "regimes": {}}
    short = (AGRID >= 0.1) & (AGRID <= 1.0)
    for rname, (lo, hi, kind) in REGIMES.items():
        wgrid = dens(AGRID, lo, hi, kind)
        amean = float((wgrid * AGRID).sum() / wgrid.sum())
        ga = int(np.argmin(np.abs(AGRID - amean)))
        msgs = {"A3-0 KF state": (np.zeros_like(v_kf), v_kf)}
        msgs["A3-1 learned short"] = wls_pv(G[:, short], AGRID[short], np.ones(short.sum()))
        p0 = G[:, 0]
        msgs["A3-2 learned mean-delay"] = (p0, (G[:, ga] - p0) / (AGRID[ga] - AGRID[0]))
        msgs["A3-3 learned delay-dist"] = wls_pv(G, AGRID, wgrid)
        # evaluation weights on actual future frames
        rows = []
        for k in range(T.shape[1]):
            a = T[:, k, 0]
            ok = np.isfinite(a)
            w = np.where(ok, dens(np.nan_to_num(a), lo, hi, kind), 0.0)
            rows.append((k, a, w))
        wsum = sum(r[2] for r in rows)
        keep = wsum > 0
        out = {"mean_age_s": amean, "anchors": int(keep.sum())}
        per_arm = {}
        for bits in (None, (11, 5), (10, 4)):
            tag = "unquantised" if bits is None else f"{2 * (bits[0] + bits[1])} bit (p{bits[0]}/v{bits[1]})"
            for name, (p, v) in list(msgs.items()) + [("CEIL learned at receiver", (None, None))]:
                if name.startswith("CEIL") and bits is not None:
                    continue
                if p is not None and bits is not None:
                    pq = np.stack([quant(p[:, i], -512, 512, bits[0], phase[:, i]) for i in range(2)], 1)
                    vq = np.stack([quant(v[:, i], -20, 20, bits[1], phase[:, 2 + i]) for i in range(2)], 1)
                else:
                    pq, vq = p, v
                err_sum = np.zeros(len(F))
                for k, a, w in rows:
                    ok = w > 0
                    if not ok.any():
                        continue
                    if name.startswith("CEIL"):
                        gi = np.clip(np.searchsorted(AGRID, a[ok]), 1, len(AGRID) - 1)
                        f = ((a[ok] - AGRID[gi - 1]) / (AGRID[gi] - AGRID[gi - 1]))[:, None]
                        xh = G[ok, gi - 1] * (1 - f) + G[ok, gi] * f
                    else:
                        xh = pq[ok] + vq[ok] * a[ok, None]
                    e = np.linalg.norm(xh - T[ok, k, 1:], axis=1)
                    err_sum[ok] += w[ok] * e
                per_arm[(tag, name)] = np.where(keep, err_sum / np.where(keep, wsum, 1), np.nan)
        base = {tag: per_arm[(tag, "A3-0 KF state")] for tag in {t for t, _ in per_arm}}
        tab = {}
        for (tag, name), e in per_arm.items():
            d = e - base[tag]
            us = np.unique(scene[keep])
            S = np.array([np.nansum(d[keep & (scene == u)]) for u in us])
            N = np.array([np.sum(keep & (scene == u)) for u in us])
            bs = [S[i].sum() / N[i].sum() for i in (rng.integers(0, len(us), len(us)) for _ in range(2000))]
            tab.setdefault(tag, {})[name] = {"mean_err_m": float(np.nanmean(e[keep])), "p90": float(np.nanquantile(e[keep], .9)),
                                             "diff_vs_A3-0": float(S.sum() / N.sum()),
                                             "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}
        out["arms"] = tab
        # part 2: bit split sweep for the KF state at 32 bits total (b_p + b_v = 16)
        sweep = {}
        for bp in range(8, 15):
            bv = 16 - bp
            pq = np.stack([quant(np.zeros(len(F)), -512, 512, bp, phase[:, i]) for i in range(2)], 1)
            vq = np.stack([quant(v_kf[:, i], -20, 20, bv, phase[:, 2 + i]) for i in range(2)], 1)
            es = np.zeros(len(F))
            for k, a, w in rows:
                ok = w > 0
                es[ok] += w[ok] * np.linalg.norm(pq[ok] + vq[ok] * a[ok, None] - T[ok, k, 1:], axis=1)
            sweep[f"p{bp}/v{bv}"] = float(np.mean(es[keep] / wsum[keep]))
        out["kf_split_sweep_32bit"] = sweep
        res["regimes"][rname] = out
        print(rname, f"(mean age {amean:.2f}s)")
        for tag, d in tab.items():
            print("  ", tag, " | ".join(f"{n.split()[0]} {x['mean_err_m']:.3f} ({x['diff_vs_A3-0']:+.3f} [{x['ci95'][0]:+.3f},{x['ci95'][1]:+.3f}])" for n, x in d.items()))
        best = min(sweep, key=sweep.get)
        print("   KF 32-bit split sweep:", {k: round(x, 3) for k, x in sweep.items()}, "best", best)
    json.dump(res, open(out_json, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:6])
