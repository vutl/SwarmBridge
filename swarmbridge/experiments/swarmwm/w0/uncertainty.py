"""W0 predictive-uncertainty study: why are turning vehicles under-covered, and which predictive distribution fixes it?

Same OBJ-T backbone, inputs and recipe as train_w0b.py (residual over KF-CV; 120 fit train scenes, 20 reserved train
scenes = every 7th scene id, used only for calibration; evaluation on val; 2 seeds). Only the output head changes.

Heads ("kinds"):
  lap1    single per-axis Laplace (round-2 reference);
  gau1    single Gaussian with full 2x2 covariance (correlation rho);
  stu1    single bivariate Student-t with full 2x2 scale matrix and a per-case learned df (heavy tails + correlation);
  lmixK   K-component mixture of per-axis Laplace, weights depend on (context, horizon), mixture NLL;
  gmixK   K-component mixture of full-covariance Gaussians, same;
  mtpK    MTP-style multimodal trajectory head: K mode trajectories (Laplace, function of horizon) + one set of mode
          probabilities per anchor; trained on ALL future frames of an anchor with winner-takes-all on ADE (relaxed,
          eps = 0.05) + cross-entropy on the winning mode. Evaluated as a mixture with anchor-level weights.
Post-hoc calibration (fitted on the reserved scenes only), one multiplicative factor on every scale parameter:
  raw     none;
  glob    one factor per horizon bin (round-2 style);
  ctx     one factor per (horizon bin x speed bin x heading-rate bin x missed x young) cell, hierarchical fall-back
          to coarser cells with < 300 reserved pairs. All four features are causal (KF state + detection history);
  ctxhr   one factor per (horizon bin x heading-rate bin) only.
  Factors are fitted so that the 90 % HPD region covers 90 % on the reserved pairs of the cell (bisection).
  "turning" is a GT-future label: used for evaluation and for clearly marked oracle diagnostics only.

Coverage definitions (all arms alike):
  HPD-level u = P_{Z ~ p}(p(Z) >= p(y)) (closed form for single components, Monte Carlo with 512 samples per case for
  mixtures); covered at level q iff u <= q. Reliability = coverage at q = 0.1 ... 0.9.
  marginal: per-axis central interval from the marginal CDF (PIT), averaged over the two axes.
  box90: both per-axis 90 % central intervals at once (the round-2 statistic; nominal 0.81 for independent axes).

Usage:
  python -I uncertainty.py main  <train npz> <val npz> <v1.0 root> <out dir> [--kinds ... --seeds 0 1]
  python -I uncertainty.py loto  <train npz> <val npz> <v1.0 root> <out dir> --kinds lap1 <best>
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
from scipy import special as sps
from scipy import stats as sst

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_w0 as W  # noqa: E402

L, NH = W.L, W.NH
SN = np.array([20.0, 20.0, 5.0, 5.0, 1.0], np.float32)
BINS = W.BINS
LV = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
SUBS = ("all", "turning", "nonturn", "missed", "young")
VARIANTS = ("raw", "glob", "ctx", "ctxhr")
DEV = os.environ.get("W0U_DEV", "cuda" if torch.cuda.is_available() else "cpu")
M_EVAL, M_FIT, NMIN = 512, 128, 300


# ---------------------------------------------------------------- model
class Net(nn.Module):
    """OBJ-T backbone identical to train_w0.ObjT (same parameter names and creation order) with a configurable head."""
    def __init__(self, nin, nout, nanc=0, d=64):
        super().__init__()
        self.ego = nn.Linear(nin, d)
        self.nb = nn.Linear(5, d)
        layer = nn.TransformerEncoderLayer(d, 4, 128, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(d + 3, 128), nn.GELU(), nn.Linear(128, nout))
        self.anc = nn.Linear(d, nanc) if nanc else None

    def encode(self, F, NB):
        tok = torch.cat([self.ego(F)[:, None], self.nb(NB)], 1)
        mask = torch.cat([torch.zeros_like(NB[:, :1, 4], dtype=torch.bool), NB[:, :, 4] < 0.5], 1)
        return self.enc(tok, src_key_padding_mask=mask)[:, 0]

    def forward(self, F, NB, dt):
        z = self.encode(F, NB)
        out = self.head(torch.cat([z, W.dfeat(dt)], -1))
        return torch.cat([out, self.anc(z)], -1) if self.anc is not None else out


def spec(kind):
    if kind == "lap1":
        return dict(K=1, comp="lap", nout=4, nanc=0)
    if kind == "gau1":
        return dict(K=1, comp="gau", nout=5, nanc=0)
    if kind == "stu1":
        return dict(K=1, comp="t", nout=6, nanc=0)
    K = int(kind[4:]) if kind[:4] in ("lmix", "gmix") else int(kind[3:])
    if kind.startswith("lmix"):
        return dict(K=K, comp="lap", nout=5 * K, nanc=0)
    if kind.startswith("gmix"):
        return dict(K=K, comp="gau", nout=6 * K, nanc=0)
    if kind.startswith("mtp"):
        return dict(K=K, comp="lap", nout=4 * K, nanc=K)
    raise ValueError(kind)


def unpack(kind, out):
    """network output -> mixture parameters: logw (N,K), m (N,K,2) residual means, sc (N,K,2), rho (N,K), nu (N,K)."""
    sp = spec(kind)
    K, N = sp["K"], out.shape[0]
    z = torch.zeros(N, K, device=out.device)
    if kind in ("lap1", "gau1", "stu1"):
        m, sc = out[:, None, :2], torch.exp(out[:, None, 2:4].clamp(-3, 4))
        rho = 0.95 * torch.tanh(out[:, None, 4]) if kind != "lap1" else z
        nu = (2.1 + nn.functional.softplus(out[:, None, 5])).clamp(max=200.0) if kind == "stu1" else z + 1e9
        return z, m, sc, rho, nu
    if sp["comp"] == "lap":                                         # lmixK and mtpK
        o = out[:, :4 * K].reshape(N, K, 4)
        return torch.log_softmax(out[:, 4 * K:5 * K], -1), o[..., :2], torch.exp(o[..., 2:4].clamp(-3, 4)), z, z + 1e9
    o = out[:, :5 * K].reshape(N, K, 5)
    return (torch.log_softmax(out[:, 5 * K:6 * K], -1), o[..., :2], torch.exp(o[..., 2:4].clamp(-3, 4)),
            0.95 * torch.tanh(o[..., 4]), z + 1e9)


def maha(r, sc, rho):
    zx, zy = r[..., 0] / sc[..., 0], r[..., 1] / sc[..., 1]
    return (zx * zx - 2 * rho * zx * zy + zy * zy) / (1 - rho ** 2)


def comp_logpdf(r, sc, rho, nu, comp):
    if comp == "lap":
        return -(r.abs() / sc).sum(-1) - torch.log(2 * sc).sum(-1)
    q = maha(r, sc, rho)
    logdet = torch.log(sc[..., 0]) + torch.log(sc[..., 1]) + 0.5 * torch.log(1 - rho ** 2)
    if comp == "gau":
        return -0.5 * q - math.log(2 * math.pi) - logdet
    return (torch.lgamma((nu + 2) / 2) - torch.lgamma(nu / 2) - torch.log(nu * math.pi) - logdet
            - (nu + 2) / 2 * torch.log1p(q / nu))


def mix_logpdf(y, logw, m, sc, rho, nu, comp):
    return torch.logsumexp(logw + comp_logpdf(y[:, None, :] - m, sc, rho, nu, comp), -1)


# ---------------------------------------------------------------- training
def nparams(net):
    return int(sum(p.numel() for p in net.parameters()))


def train_net(kind, seed, F, NB, T, mF, sF, epochs, dev, eps=0.05):
    sp = spec(kind)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net(F.shape[1], sp["nout"], sp["nanc"]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = None
    Ft = torch.from_numpy((F - mF) / sF).to(dev)
    Nt = torch.from_numpy(NB / SN).to(dev)
    mtp = kind.startswith("mtp")
    if mtp:
        okT = np.isfinite(T[:, :, 0])
        Mk = torch.from_numpy(okT).to(dev)
        DT = torch.from_numpy(np.where(okT, T[:, :, 0], 1.0).astype(np.float32)).to(dev)
        YR = torch.from_numpy(np.nan_to_num(T[:, :, 1:] - F[:, None, L * NH:L * NH + 2] * T[:, :, :1]).astype(np.float32)).to(dev)
    K = sp["K"]
    for ep in range(epochs):
        a, k = W.pairs(T, rng, one_per_anchor=True)
        perm = rng.permutation(len(a))
        bs = 512
        spe = math.ceil(len(a) / bs)
        if sched is None:
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * spe)
        at = torch.from_numpy(a).to(dev)
        if not mtp:
            dtall = torch.from_numpy(T[a, k, 0]).to(dev)
            yall = torch.from_numpy(T[a, k, 1:] - F[a, L * NH:L * NH + 2] * T[a, k, :1]).to(dev)
        tot, n = 0.0, 0
        for s in range(spe):
            idx = torch.from_numpy(perm[s * bs:(s + 1) * bs]).to(dev)
            ai = at[idx]
            if not mtp:
                out = net(Ft[ai], Nt[ai], dtall[idx])
                loss = -mix_logpdf(yall[idx], *unpack(kind, out), sp["comp"]).mean()
            else:
                B, NFr = len(ai), DT.shape[1]
                z = net.encode(Ft[ai], Nt[ai])
                dt = DT[ai]
                o = net.head(torch.cat([z[:, None].expand(B, NFr, z.shape[1]), W.dfeat(dt)], -1)).reshape(B, NFr, K, 4)
                logits = net.anc(z)
                y, mk = YR[ai][:, :, None, :], Mk[ai].float()
                b = torch.exp(o[..., 2:4].clamp(-3, 4))
                nll = ((y - o[..., :2]).abs() / b + torch.log(2 * b)).sum(-1)              # (B, NF, K)
                dist = torch.linalg.norm(y - o[..., :2], dim=-1)
                nf = mk.sum(1).clamp(min=1.0)[:, None]
                ade = (dist * mk[..., None]).sum(1) / nf
                mnll = (nll * mk[..., None]).sum(1) / nf                                     # (B, K)
                win = ade.argmin(1)
                oh = nn.functional.one_hot(win, K).float()
                wt = oh if K == 1 else oh * (1 - eps) + (1 - oh) * eps / (K - 1)
                loss = ((wt * mnll).sum(1) + nn.functional.cross_entropy(logits, win, reduction="none")).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot, n = tot + loss.item() * len(idx), n + len(idx)
        print(f"  {kind} s{seed} epoch {ep} loss {tot / n:.3f}", flush=True)
    net.eval()
    return net


@torch.no_grad()
def predict(net, kind, F, NB, T, a, k, mF, sF, dev):
    outs = {n: [] for n in ("logw", "m", "sc", "rho", "nu")}
    for s in range(0, len(a), 16384):
        ai, ki = a[s:s + 16384], k[s:s + 16384]
        out = net(torch.from_numpy((F[ai] - mF) / sF).to(dev), torch.from_numpy(NB[ai] / SN).to(dev),
                  torch.from_numpy(T[ai, ki, 0]).to(dev))
        for n, v in zip(outs, unpack(kind, out)):
            outs[n].append(v.cpu().numpy())
    P = {n: np.concatenate(v) for n, v in outs.items()}
    P["comp"] = spec(kind)["comp"]
    return P


def sub(P, idx):
    return {n: (v[idx] if isinstance(v, np.ndarray) else v) for n, v in P.items()}


# ---------------------------------------------------------------- densities: NLL, HPD level, marginal PIT
def _t(x, dev):
    return torch.from_numpy(np.ascontiguousarray(x)).to(dev)


@torch.no_grad()
def dens_eval(P, y, s, M=M_EVAL, seed=0, want=("nll", "u", "pit"), dev=DEV):
    """per-pair NLL (nats, 2-D), HPD level u, marginal PIT (N,2) of the mixture with every scale multiplied by s."""
    comp, N, K = P["comp"], len(y), P["logw"].shape[1]
    if N == 0:
        return {w: (np.zeros((0, 2), np.float32) if w == "pit" else np.zeros(0, np.float32)) for w in want}
    res = {w: [] for w in want}
    ch = 8192 if K == 1 else max(256, 2 ** 21 // (M * K))
    for c0 in range(0, N, ch):
        sl = slice(c0, c0 + ch)
        logw, m, rho, nu = _t(P["logw"][sl], dev), _t(P["m"][sl], dev), _t(P["rho"][sl], dev), _t(P["nu"][sl], dev)
        ss = _t(s[sl].astype(np.float32), dev)
        sc = _t(P["sc"][sl], dev) * ss[:, None, None]
        yy = _t(y[sl], dev)
        r = yy[:, None, :] - m
        lp = torch.logsumexp(logw + comp_logpdf(r, sc, rho, nu, comp), -1)
        if "nll" in want:
            res["nll"].append((-lp).cpu().numpy())
        if "u" in want:
            if K == 1:
                if comp == "lap":
                    zz = (r.abs() / sc).sum(-1)[:, 0]
                    u = 1 - (1 + zz) * torch.exp(-zz)
                elif comp == "gau":
                    u = 1 - torch.exp(-0.5 * maha(r, sc, rho)[:, 0])
                else:
                    q, n_ = maha(r, sc, rho)[:, 0], nu[:, 0]
                    u = 1 - torch.pow(1 + q / n_, -n_ / 2)
            else:
                g = torch.Generator(device=dev).manual_seed(seed * 1000003 + c0)
                n_ = len(yy)
                ci = torch.multinomial(torch.exp(logw), M, replacement=True, generator=g)       # (n, M)
                gm = torch.gather(m, 1, ci[..., None].expand(n_, M, 2))
                gs = torch.gather(sc, 1, ci[..., None].expand(n_, M, 2))
                if comp == "lap":
                    uu = torch.rand(n_, M, 2, generator=g, device=dev) - 0.5
                    noise = -torch.sign(uu) * torch.log1p(-2 * uu.abs().clamp(max=0.4999999)) * gs
                else:
                    gr = torch.gather(rho, 1, ci)
                    e = torch.randn(n_, M, 2, generator=g, device=dev)
                    noise = torch.stack([gs[..., 0] * e[..., 0],
                                         gs[..., 1] * (gr * e[..., 0] + torch.sqrt(1 - gr ** 2) * e[..., 1])], -1)
                smp = gm + noise
                lps = torch.logsumexp(logw[:, None] + comp_logpdf(smp[:, :, None, :] - m[:, None], sc[:, None], rho[:, None],
                                                                  nu[:, None], comp), -1)
                u = (lps > lp[:, None]).float().mean(1)
            res["u"].append(u.cpu().numpy())
        if "pit" in want:
            zt = r / sc                                                                         # (n, K, 2)
            if comp == "lap":
                cdf = 0.5 + 0.5 * torch.sign(zt) * (1 - torch.exp(-zt.abs()))
            elif comp == "gau":
                cdf = torch.special.ndtr(zt)
            else:
                cdf = torch.from_numpy(sps.stdtr(nu.cpu().numpy()[..., None], zt.cpu().numpy())).to(dev)
            res["pit"].append((torch.exp(logw)[..., None] * cdf).sum(1).cpu().numpy())
    return {w: np.concatenate(v) for w, v in res.items()}


def fit_scales(P, y, cells, ncell, target=0.9, iters=26, M=M_FIT):
    lo, hi = np.full(ncell, math.log(0.1)), np.full(ncell, math.log(20.0))
    cnt = np.bincount(cells, minlength=ncell)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        u = dens_eval(P, y, np.exp(mid[cells]), M=M, want=("u",))["u"]
        cov = np.bincount(cells, weights=(u <= target), minlength=ncell) / np.maximum(cnt, 1)
        under = cov < target
        lo, hi = np.where(under, mid, lo), np.where(under, hi, mid)
    return np.exp(0.5 * (lo + hi))


# ---------------------------------------------------------------- features, subsets
def heading_rate(F):
    """causal turn-rate estimate (rad/s, + = left) from the whole detection history: past detections of a vehicle on a
    circle lie off the backward constant-velocity line by ~ 0.5 * v * w * tau^2; least-squares fit of w over the
    detected history points (>= 2, tau > 0). nan if speed < 2 m/s or too few points. (A 3-point estimate is noise-
    dominated at 0.5 m detection noise.)"""
    H = F[:, :L * NH].reshape(-1, L, NH)
    v = F[:, L * NH:L * NH + 2]
    spd = np.linalg.norm(v, axis=1)
    h = v / np.maximum(spd, 1e-6)[:, None]
    n = np.stack([-h[:, 1], h[:, 0]], 1)
    tau = H[:, :, 2]
    det = (H[:, :, 3] > 0) & (tau > 1e-3)
    lat = ((H[:, :, 0:2] + v[:, None, :] * tau[..., None]) * n[:, None, :]).sum(-1)
    c = 0.5 * spd[:, None] * tau ** 2
    num, den = (lat * c * det).sum(1), (c * c * det).sum(1)
    ok = (det.sum(1) >= 2) & (spd >= 2.0) & (den > 1e-6)
    return np.where(ok, num / np.maximum(den, 1e-9), np.nan)


def anchor_feats(F, hr_thr):
    w = heading_rate(F)
    hr = np.where(np.isnan(w), 3, np.digitize(np.abs(np.nan_to_num(w)), hr_thr)).astype(np.int64)
    spd = np.linalg.norm(F[:, L * NH:L * NH + 2], axis=1)
    H = F[:, :L * NH].reshape(-1, L, NH)
    return dict(w=w, hr=hr, spd=spd, spdb=np.digitize(spd, [2.0, 6.0, 10.0]).astype(np.int64),
                miss=((H[:, 0, 3] < 0.5) | (H[:, 1, 3] < 0.5)).astype(np.int64),
                young=(F[:, L * NH + 8] <= 3).astype(np.int64), age=F[:, L * NH + 8], v=F[:, L * NH:L * NH + 2])


def turn_info(T, a, k):
    """GT-future turning label exactly as train_w0b.turning, plus the signed turn angle (rad, nan if not eligible)."""
    kk = np.maximum(k, 2)
    d0 = T[a, 1, 1:] - T[a, 0, 1:]
    d1 = T[a, kk, 1:] - T[a, kk - 1, 1:]
    ok = (k >= 2) & (np.linalg.norm(d0, axis=1) > 0.5) & (np.linalg.norm(d1, axis=1) > 0.5)
    ok &= np.isfinite(d0).all(1) & np.isfinite(d1).all(1)
    ang = np.arctan2(d0[:, 0] * d1[:, 1] - d0[:, 1] * d1[:, 0], (d0 * d1).sum(1))
    ang = np.where(ok, ang, np.nan)
    return ok & (np.abs(np.nan_to_num(ang)) > math.radians(20)), ang


class PairSet:
    """(anchor, future frame) pairs of one split with residual targets, bins, subsets and causal features."""
    def __init__(self, F, NB, T, Mt, a, k, hr_thr):
        self.F, self.NB, self.T, self.Mt, self.a, self.k = F, NB, T, Mt, a, k
        self.dt = T[a, k, 0]
        self.yres = (T[a, k, 1:] - F[a, L * NH:L * NH + 2] * T[a, k, :1]).astype(np.float32)
        self.scene = Mt[a, 0]
        af = anchor_feats(F, hr_thr)
        self.af = af
        self.pf = {n: v[a] for n, v in af.items()}
        self.turn, self.ang = turn_info(T, a, k)
        self.bins = {b: np.abs(self.dt - b) <= 0.25 * b for b in BINS}
        self.subs = {"all": np.ones(len(a), bool), "turning": self.turn, "nonturn": ~self.turn,
                     "missed": self.pf["miss"] > 0, "young": self.pf["young"] > 0}


def make_pairs(F, NB, T, Mt, mask_anchor, hr_thr, bins_only=False):
    a, k = W.pairs(T)
    keep = mask_anchor[a]
    a, k = a[keep], k[keep]
    if bins_only:
        dt = T[a, k, 0]
        inb = np.zeros(len(a), bool)
        for b in BINS:
            inb |= np.abs(dt - b) <= 0.25 * b
        a, k = a[inb], k[inb]
    return PairSet(F, NB, T, Mt, a, k, hr_thr)


def ctx_levels(pf, idx, mode):
    """cell codes of the eval/reserved pairs idx, finest level first (the root level is the global per-bin scale)."""
    spd, hr, mi, yo = pf["spdb"][idx], pf["hr"][idx], pf["miss"][idx], pf["young"][idx]
    if mode == "ctx":
        return [spd * 32 + hr * 4 + mi * 2 + yo, 1000 + spd * 4 + hr, 2000 + hr]
    return [2000 + hr]


def fit_hier(P, y, levels, nmin=NMIN, iters=18):
    """one scale per cell with >= nmin reserved pairs, at every level (pairs of smaller cells excluded at that level)."""
    fitted = []
    for l in levels:
        codes, cnt = np.unique(l, return_counts=True)
        codes, cnt = codes[cnt >= nmin], cnt[cnt >= nmin]
        if len(codes) == 0:
            fitted.append((codes, np.zeros(0), cnt))
            continue
        pos = np.clip(np.searchsorted(codes, l), 0, len(codes) - 1)
        ok = codes[pos] == l
        sc = fit_scales(sub(P, np.where(ok)[0]), y[ok], pos[ok], len(codes), iters=iters)
        fitted.append((codes, sc, cnt))
    return fitted


def apply_hier(fitted, levels, fallback):
    s = np.full(len(levels[0]), np.nan)
    for (codes, sc, _), l in zip(fitted, levels):
        if len(codes) == 0:
            continue
        pos = np.clip(np.searchsorted(codes, l), 0, len(codes) - 1)
        ok = (codes[pos] == l) & np.isnan(s)
        s[ok] = sc[pos[ok]]
    return np.where(np.isnan(s), fallback, s)


# ---------------------------------------------------------------- calibration + evaluation of one model
def calibrate(P_res, R, kind, rng_seed=0, cap=100000):
    """fit per-bin scale factors (glob, ctx, ctxhr) on the reserved pairs."""
    K = P_res["logw"].shape[1]
    cal = {}
    for b in BINS:
        idx = np.where(R.bins[b])[0]
        if K > 1 and len(idx) > cap:
            idx = np.sort(np.random.default_rng(rng_seed).choice(idx, cap, replace=False))
        Pb, yb = sub(P_res, idx), R.yres[idx]
        cal[b] = {"glob": float(fit_scales(Pb, yb, np.zeros(len(idx), np.int64), 1)[0]), "n_fit": int(len(idx))}
        for mode in ("ctx", "ctxhr"):
            cal[b][mode] = fit_hier(Pb, yb, ctx_levels(R.pf, idx, mode))
    return cal


def apply_cal(cal, b, mode, Vpf, vidx):
    """per-pair scale for the eval pairs vidx (indices into the eval PairSet) under variant mode."""
    if mode == "raw":
        return np.ones(len(vidx))
    if mode == "glob":
        return np.full(len(vidx), cal[b]["glob"])
    return apply_hier(cal[b][mode], ctx_levels(Vpf, vidx, mode), cal[b]["glob"])


def point_errors(P, y):
    w = np.exp(P["logw"])
    mean = (w[..., None] * P["m"]).sum(1)
    top = P["m"][np.arange(len(y)), P["logw"].argmax(1)]
    dk = np.linalg.norm(P["m"] - y[:, None], axis=2)
    return {"err": np.linalg.norm(mean - y, axis=1), "err_top": np.linalg.norm(top - y, axis=1), "err_min": dk.min(1)}


def summarize(vals, sel):
    """summary of per-pair arrays (dict) on mask sel."""
    if sel.sum() == 0:
        return None
    o = {"n": int(sel.sum())}
    e = vals["err"][sel]
    o.update(mean=float(e.mean()), p90=float(np.quantile(e, .9)), err_top=float(vals["err_top"][sel].mean()),
             err_min=float(vals["err_min"][sel].mean()), nll=float(vals["nll"][sel].mean()))
    u = vals["u"][sel]
    o["hpd"] = [float((u <= q).mean()) for q in LV]
    o["cov90"], o["cov50"] = o["hpd"][8], o["hpd"][4]
    pit = vals["pit"][sel]
    dev_ = np.abs(pit - 0.5)
    o["marg90"], o["marg50"] = float((dev_ <= 0.45).mean()), float((dev_ <= 0.25).mean())
    o["box90"] = float((dev_ <= 0.45).all(1).mean())
    o["pit_hist"] = (np.histogram(pit.ravel(), bins=10, range=(0, 1))[0] / pit.size).round(4).tolist()
    return o


def eval_model(kind, P_val, V, cal, scene_ids=None, variants=VARIANTS):
    """per-variant, per-bin per-pair arrays on the eval pairs V (optionally restricted to pairs whose anchor scene is
    in scene_ids). Returns {variant: {bin: {'idx':..., 'err':..., 'nll':..., 'u':..., 'pit':...}}}."""
    out = {}
    base = point_errors(P_val, V.yres)
    restrict = np.ones(len(V.a), bool) if scene_ids is None else np.isin(V.scene, scene_ids)
    for mode in variants:
        out[mode] = {}
        for b in BINS:
            idx = np.where(V.bins[b] & restrict)[0]
            s = apply_cal(cal, b, mode, V.pf, idx)
            d = dens_eval(sub(P_val, idx), V.yres[idx], s)
            d.update({n: v[idx] for n, v in base.items()})
            d["idx"], d["s"] = idx, s
            out[mode][b] = d
    return out, base


def tables_for(ev, V, ref=None, diff_variants=("glob", "ctx")):
    """summaries by variant/bin/subset, and bootstrap differences vs ref (= lap1 glob arrays of the same seed)."""
    res = {}
    for mode, bd in ev.items():
        res[mode] = {}
        for b, d in bd.items():
            res[mode][str(b)] = {}
            for sn in SUBS:
                sm = V.subs[sn][d["idx"]]
                sm_ = summarize(d, sm)
                if sm_ is None:
                    continue
                res[mode][str(b)][sn] = sm_
                if ref is not None and mode in diff_variants:
                    r = ref[b]
                    assert np.array_equal(r["idx"], d["idx"])
                    sc = V.scene[d["idx"]]
                    sm_["vs_lap1glob"] = {
                        "err": W.boot_diff(d["err"], r["err"], sc, sm),
                        "nll": W.boot_diff(d["nll"], r["nll"], sc, sm),
                        "cov90": W.boot_diff((d["u"] <= 0.9).astype(float), (r["u"] <= 0.9).astype(float), sc, sm),
                        "cov50": W.boot_diff((d["u"] <= 0.5).astype(float), (r["u"] <= 0.5).astype(float), sc, sm)}
    return res


def cal_info(cal):
    o = {}
    for b in BINS:
        o[str(b)] = {"glob": cal[b]["glob"], "n_fit": cal[b]["n_fit"]}
        for mode in ("ctx", "ctxhr"):
            o[str(b)][mode] = [{"codes": c.tolist(), "scales": np.round(sc, 4).tolist(), "n": n.tolist()} for c, sc, n in cal[b][mode]]
    return o


# ---------------------------------------------------------------- diagnostics
def auc(score, lab):
    from sklearn.metrics import roc_auc_score
    if lab.sum() == 0 or lab.all():
        return None
    return float(roc_auc_score(lab, score))


def diag_turning(P_val, V, P_res, R, cal, ev):
    """lap1-only diagnosis of turning under-coverage (glob variant). Uses the GT turning label (evaluation only)."""
    out = {}
    for b in BINS:
        d = ev["glob"][b]
        idx = d["idx"]
        tv = V.turn[idx]
        r = V.yres[idx] - P_val["m"][idx, 0]                                                  # GT minus prediction
        bgeo = np.sqrt(P_val["sc"][idx, 0, 0] * P_val["sc"][idx, 0, 1])
        err = d["err"]
        v = V.pf["v"][idx]
        spd = np.linalg.norm(v, axis=1)
        h = v / np.maximum(spd, 1e-6)[:, None]
        nrm = np.stack([-h[:, 1], h[:, 0]], 1)
        sg = np.sign(np.nan_to_num(V.ang[idx]))
        along, lat = (r * h).sum(1), (r * nrm).sum(1) * sg                                     # lat > 0: GT further into the turn
        mv = tv & (spd > 1.0)
        sc = V.scene[idx]
        o = {"n_turn": int(tv.sum()), "prev_turn_val": float(tv.mean())}
        z0 = np.zeros(len(idx))
        if mv.sum() > 20:
            o["bias_along_turn"] = W.boot_diff(along, z0, sc, mv)
            o["bias_lat_turn"] = W.boot_diff(lat, z0, sc, mv)
            o["bias_frac_turn"] = float(np.hypot(along[mv].mean(), lat[mv].mean()) / np.linalg.norm(r[mv], axis=1).mean())
            o["mean_absnorm_err_turn"] = float(np.linalg.norm(r[mv], axis=1).mean())
            nt = ~tv & (spd > 1.0) & np.isfinite(V.ang[idx])
            o["bias_along_nonturn_eligible"] = float(along[nt].mean()) if nt.sum() else None
        for nm, m_ in (("turn", tv), ("nonturn", ~tv)):
            if m_.sum() > 20:
                o[f"spearman_b_err_{nm}"] = float(sst.spearmanr(bgeo[m_], err[m_])[0])
                o[f"median_b_{nm}"] = float(np.median(bgeo[m_]))
                o[f"median_err_{nm}"] = float(np.median(err[m_]))
        # anticipation: is the turn visible in causal features?
        w = np.abs(np.nan_to_num(V.pf["w"][idx]))
        o["auc_turn_by_causal_hrate"] = auc(w, tv)
        o["auc_turn_by_pred_scale"] = auc(bgeo, tv)
        o["hr_cat_dist_turn"] = np.bincount(V.pf["hr"][idx][tv], minlength=4).tolist()
        o["hr_cat_dist_nonturn"] = np.bincount(V.pf["hr"][idx][~tv], minlength=4).tolist()
        o["speed_median_turn"] = float(np.median(spd[tv])) if tv.sum() else None
        o["speed_median_nonturn"] = float(np.median(spd[~tv]))
        # reserved split: same quantities for the mismatch check
        ridx = np.where(R.bins[b])[0]
        rt = R.turn[ridx]
        Pr = sub(P_res, ridx)
        u_r = dens_eval(Pr, R.yres[ridx], np.full(len(ridx), cal[b]["glob"]), want=("u",))["u"]
        o["reserved_cov90_glob_turn"] = float((u_r[rt] <= 0.9).mean()) if rt.sum() else None
        o["reserved_cov90_glob_all"] = float((u_r <= 0.9).mean())
        o["reserved_prev_turn"] = float(rt.mean())
        # oracle turn-conditional scale fitted on reserved turning pairs, applied to val turning pairs
        if rt.sum() >= 50 and tv.sum() >= 20:
            s_rt = float(fit_scales(sub(Pr, np.where(rt)[0]), R.yres[ridx][rt], np.zeros(rt.sum(), np.int64), 1)[0])
            s_vt = float(fit_scales(sub(P_val, idx[tv]), V.yres[idx][tv], np.zeros(tv.sum(), np.int64), 1)[0])
            o["scale_glob"], o["scale_oracle_turn_reserved"], o["scale_needed_turn_val"] = cal[b]["glob"], s_rt, s_vt
            ut = dens_eval(sub(P_val, idx[tv]), V.yres[idx][tv], np.full(tv.sum(), s_rt), want=("u", "nll"))
            o["oracle_turnscale_cov90_turn"] = float((ut["u"] <= 0.9).mean())
            o["oracle_turnscale_cov50_turn"] = float((ut["u"] <= 0.5).mean())
            o["oracle_turnscale_nll_turn"] = float(ut["nll"].mean())
            # oracle bias removal: subtract the reserved turning mean bias (turn frame) from the prediction
            rr = R.yres[ridx] - Pr["m"][:, 0]
            rv = R.pf["v"][ridx]
            rs = np.linalg.norm(rv, axis=1)
            rh = rv / np.maximum(rs, 1e-6)[:, None]
            rn = np.stack([-rh[:, 1], rh[:, 0]], 1)
            rsg = np.sign(np.nan_to_num(R.ang[ridx]))
            rm = rt & (rs > 1.0)
            if rm.sum() >= 50 and mv.sum() > 20:
                ba, bl = (rr * rh).sum(1)[rm].mean(), ((rr * rn).sum(1) * rsg)[rm].mean()
                o["reserved_bias_along_lat_turn"] = [float(ba), float(bl)]
                Pt = sub(P_val, idx[mv])
                Pt["m"] = Pt["m"].copy()
                Pt["m"][:, 0] += ba * h[mv] + bl * (nrm[mv] * sg[mv][:, None])
                for nm_, ss in (("glob", cal[b]["glob"]), ("oracle_scale", s_rt)):
                    ub = dens_eval(Pt, V.yres[idx][mv], np.full(mv.sum(), ss), want=("u",))["u"]
                    o[f"oracle_biasfix_{nm_}_cov90_turnmoving"] = float((ub <= 0.9).mean())
                o["glob_cov90_turnmoving"] = float((d["u"][mv] <= 0.9).mean())
        out[str(b)] = o
    return out


def diag_modes(P_val, V, ev):
    """multimodality descriptors for K >= 2 heads (glob variant)."""
    out = {}
    for b in BINS:
        d = ev["glob"][b]
        idx, s = d["idx"], d["s"]
        logw, m, sc = P_val["logw"][idx], P_val["m"][idx], P_val["sc"][idx] * s[:, None, None]
        w = np.exp(logw)
        ent = np.exp(-(w * logw).sum(1))
        o2 = np.argsort(-w, 1)[:, :2]
        ar = np.arange(len(idx))
        m1, m2 = m[ar, o2[:, 0]], m[ar, o2[:, 1]]
        s1 = np.sqrt(sc[ar, o2[:, 0]].prod(1))
        s2 = np.sqrt(sc[ar, o2[:, 1]].prod(1))
        sep = np.linalg.norm(m1 - m2, axis=1) / (0.5 * (s1 + s2))
        y = V.yres[idx]
        dk = np.linalg.norm(m - y[:, None], axis=2) / np.sqrt(sc.prod(2))
        on = dk.min(1) < 1.0
        seg = m2 - m1
        t = ((y - m1) * seg).sum(1) / np.maximum((seg ** 2).sum(1), 1e-9)
        perp = np.abs(seg[:, 0] * (y - m1)[:, 1] - seg[:, 1] * (y - m1)[:, 0]) / np.maximum(np.linalg.norm(seg, axis=1), 1e-9)
        between = ~on & (t > 0.2) & (t < 0.8) & (perp < 0.5 * (s1 + s2)) & (sep > 2.0)
        o = {}
        for sn in ("all", "turning", "nonturn"):
            sm = V.subs[sn][idx]
            if sm.sum() < 20:
                continue
            o[sn] = {"eff_comp_mean": float(ent[sm].mean()), "w2_gt_0.1": float((w[sm].max(1) < 0.9).mean()),
                     "sep_median": float(np.median(sep[sm])), "frac_sep_gt2": float((sep[sm] > 2).mean()),
                     "gt_on_mode": float(on[sm].mean()), "gt_between_modes": float(between[sm].mean()),
                     "err_mean": float(d["err"][sm].mean()), "err_top": float(d["err_top"][sm].mean()),
                     "err_min": float(d["err_min"][sm].mean())}
        out[str(b)] = o
    return out


def ade_fde(P_all, V, horizon=5.0):
    """anchor-level ADE/FDE (dt <= horizon) for the mixture mean, the top-weight component and min over components."""
    sel = V.dt <= horizon
    a, k = V.a[sel], V.k[sel]
    y = V.yres[sel]
    w = np.exp(P_all["logw"][sel])
    m = P_all["m"][sel]
    mean = (w[..., None] * m).sum(1)
    if P_all["logw"].shape[1] > 1:
        top = m[np.arange(len(a)), P_all["logw"][sel].argmax(1)]
    else:
        top = mean
    dk = np.linalg.norm(m - y[:, None], axis=2)                                             # (n, K)
    ua, inv = np.unique(a, return_inverse=True)
    nf = np.bincount(inv)
    em, et = np.linalg.norm(mean - y, axis=1), np.linalg.norm(top - y, axis=1)
    ade_m, ade_t = np.bincount(inv, em) / nf, np.bincount(inv, et) / nf
    ade_k = np.stack([np.bincount(inv, dk[:, j]) for j in range(dk.shape[1])], 1) / nf[:, None]
    lastk = np.full(len(ua), -1)
    np.maximum.at(lastk, inv, k)
    isl = k == lastk[inv]
    fde_m, fde_t, fde_k = np.zeros(len(ua)), np.zeros(len(ua)), np.zeros((len(ua), dk.shape[1]))
    fde_m[inv[isl]], fde_t[inv[isl]], fde_k[inv[isl]] = em[isl], et[isl], dk[isl]
    turn, _ = turn_info(V.T, ua, lastk)
    return dict(anchor=ua, scene=V.Mt[ua, 0], turn=turn, ade=ade_m, ade_top=ade_t, minade=ade_k.min(1),
                fde=fde_m, fde_top=fde_t, minfde=fde_k.min(1), longest_dt=V.T[ua, lastk, 0])


def ade_summary(A, ref=None):
    o = {}
    for sn, m in (("all", np.ones(len(A["anchor"]), bool)), ("turning", A["turn"]),
                  ("all_long", A["longest_dt"] >= 3.0), ("turning_long", A["turn"] & (A["longest_dt"] >= 3.0))):
        if m.sum() == 0:
            continue
        o[sn] = {"n": int(m.sum())}
        for n in ("ade", "ade_top", "minade", "fde", "fde_top", "minfde"):
            o[sn][n] = float(A[n][m].mean())
            if ref is not None and n in ("ade", "minade", "fde", "minfde"):
                assert np.array_equal(ref["anchor"], A["anchor"])
                base = "ade" if "ade" in n else "fde"
                o[sn][f"{n}_vs_lap1_{base}"] = W.boot_diff(A[n], ref[base], A["scene"], m)
    return o


def heading_frame(pf, idx):
    v = pf["v"][idx]
    spd = np.linalg.norm(v, axis=1)
    h = v / np.maximum(spd, 1e-6)[:, None]
    return spd, h, np.stack([-h[:, 1], h[:, 0]], 1)


def diag_causal_bias(P_val, V, P_res, R, cal, kind):
    """model bias conditioned on CAUSAL features only: lateral residual (GT - prediction) signed by the causal turn-rate
    sign, by |w| tercile; and a post-hoc causal mean correction (lateral offset = beta_bin * w, least squares on the
    reserved pairs) to test whether the bias is removable without GT-future information."""
    out = {}
    w_mean = lambda P, idx: (np.exp(P["logw"][idx])[..., None] * P["m"][idx]).sum(1)
    for b in BINS:
        o = {}
        idx = np.where(V.bins[b])[0]
        r = V.yres[idx] - w_mean(P_val, idx)
        spd, h, n = heading_frame(V.pf, idx)
        w = V.pf["w"][idx]
        known = np.isfinite(w)
        lat_s = (r * n).sum(1) * np.sign(np.nan_to_num(w))
        z0 = np.zeros(len(idx))
        sc = V.scene[idx]
        for c in range(3):
            m = known & (V.pf["hr"][idx] == c)
            if m.sum() > 50:
                o[f"lat_signed_by_w_tercile{c}"] = W.boot_diff(lat_s, z0, sc, m)
                o[f"lat_signed_by_w_tercile{c}_turning"] = W.boot_diff(lat_s, z0, sc, m & V.turn[idx]) if (m & V.turn[idx]).sum() > 50 else None
                o[f"turn_prev_tercile{c}"] = float(V.turn[idx][m].mean())
        o["turn_prev_unknown_w"] = float(V.turn[idx][~known].mean())
        # coverage of turning pairs by causal turn-rate tercile (glob scale)
        u = dens_eval(sub(P_val, idx), V.yres[idx], np.full(len(idx), cal[b]["glob"]), want=("u",))["u"]
        for c in range(4):
            m = (V.pf["hr"][idx] == c) & V.turn[idx]
            o[f"cov90_turning_hrcat{c}"] = [float((u[m] <= 0.9).mean()), int(m.sum())] if m.sum() > 20 else None
        # causal post-hoc mean correction fitted on reserved pairs
        ridx = np.where(R.bins[b])[0]
        rr = R.yres[ridx] - w_mean(P_res, ridx)
        _, rh, rn = heading_frame(R.pf, ridx)
        rw = R.pf["w"][ridx]
        rk = np.isfinite(rw)
        x = np.clip(np.nan_to_num(rw), -0.5, 0.5)
        lat_r = (rr * rn).sum(1)
        beta = float((x[rk] * lat_r[rk]).sum() / max((x[rk] ** 2).sum(), 1e-9))
        xv = np.clip(np.nan_to_num(w), -0.5, 0.5)
        Pc = sub(P_val, idx)
        Pc["m"] = Pc["m"] + (beta * xv)[:, None, None] * n[:, None, :]
        d = dens_eval(Pc, V.yres[idx], np.full(len(idx), cal[b]["glob"]), want=("u", "nll"))
        e_new = np.linalg.norm(V.yres[idx] - w_mean(Pc, np.arange(len(idx))), axis=1)
        e_old = np.linalg.norm(r, axis=1)
        o["meancorr_beta_m_per_rad_s"] = beta
        o["meancorr_reserved_R2"] = float(1 - ((lat_r[rk] - beta * x[rk]) ** 2).sum() / max((lat_r[rk] ** 2).sum(), 1e-9))
        for sn in ("all", "turning"):
            m = V.subs[sn][idx]
            o[f"meancorr_{sn}"] = {"derr": W.boot_diff(e_new, e_old, sc, m), "cov90": float((d["u"][m] <= 0.9).mean()),
                                   "cov90_before": float((u[m] <= 0.9).mean())}
        out[str(b)] = o
    return out


def diag_stage(a):
    """post-hoc diagnostics on the trained main checkpoints (no training)."""
    torch.set_num_threads(a.threads)
    Ftr, NBtr, Ttr, Mtr, Fv, NBv, Tv, Mv, res_scenes, held = setup(a)
    fit = ~held
    mF, sF = Ftr[fit].mean(0), Ftr[fit].std(0) + 1e-3
    hr_thr = hr_thresholds(Ftr[fit])
    V = make_pairs(Fv, NBv, Tv, Mv, np.ones(len(Fv), bool), hr_thr)
    R = make_pairs(Ftr, NBtr, Ttr, Mtr, held, hr_thr, bins_only=True)
    jpath = os.path.join(a.out, "w0u_diag.json")
    res = json.load(open(jpath)) if os.path.exists(jpath) else {}
    for kind in a.kinds:
        for seed in a.seeds:
            net, _ = get_net(kind, seed, "main", a.out, Ftr, NBtr, Ttr, mF, sF, a.epochs, fit)
            P_val = predict(net, kind, Fv, NBv, Tv, V.a, V.k, mF, sF, DEV)
            P_res = predict(net, kind, Ftr, NBtr, Ttr, R.a, R.k, mF, sF, DEV)
            cal = {b: {"glob": float(fit_scales(sub(P_res, np.where(R.bins[b])[0]), R.yres[R.bins[b]],
                                                np.zeros(int(R.bins[b].sum()), np.int64), 1)[0])} for b in BINS}
            res[f"{kind}_s{seed}"] = clean({"causal_bias": diag_causal_bias(P_val, V, P_res, R, cal, kind)})
            json.dump(res, open(jpath, "w"), indent=1)
            print(f"diag {kind}_s{seed} done", flush=True)


# ---------------------------------------------------------------- driver helpers
def town_of_scene(v1root):
    lg = {l["token"]: l["location"] for l in json.load(open(f"{v1root}/v1.0-trainval/log.json"))}
    return {int(s["name"].split("_")[1]): lg[s["log_token"]] for s in json.load(open(f"{v1root}/v1.0-trainval/scene.json"))}


def get_net(kind, seed, tag, out, F, NB, T, mF, sF, epochs, fitmask):
    path = os.path.join(out, f"{tag}_{kind}_s{seed}.pt")
    sp = spec(kind)
    if os.path.exists(path):
        net = Net(F.shape[1], sp["nout"], sp["nanc"]).to(DEV)
        net.load_state_dict(torch.load(path, map_location=DEV))
        net.eval()
        return net, 0.0
    t0 = time.time()
    net = train_net(kind, seed, F[fitmask], NB[fitmask], T[fitmask], mF, sF, epochs, DEV)
    torch.save(net.state_dict(), path)
    return net, time.time() - t0


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def setup(a):
    Ftr, NBtr, Ttr, Mtr = W.load(a.train)
    Fv, NBv, Tv, Mv = W.load(a.val)
    if a.smoke:                                   # tiny functional test: a few scenes per town, 1 epoch
        st = np.unique(Mtr[:, 0])
        keep = np.concatenate([st[(st >= lo) & (st < lo + 250)][:7] for lo in (0, 250, 500, 750)])
        m = np.isin(Mtr[:, 0], keep)
        Ftr, NBtr, Ttr, Mtr = Ftr[m], NBtr[m], Ttr[m], Mtr[m]
        sv = np.unique(Mv[:, 0])[:6]
        m = np.isin(Mv[:, 0], sv)
        Fv, NBv, Tv, Mv = Fv[m], NBv[m], Tv[m], Mv[m]
    res_scenes = np.unique(Mtr[:, 0])[::7]
    held = np.isin(Mtr[:, 0], res_scenes)
    return Ftr, NBtr, Ttr, Mtr, Fv, NBv, Tv, Mv, res_scenes, held


def hr_thresholds(F):
    w = np.abs(heading_rate(F))
    w = w[np.isfinite(w)]
    return np.quantile(w, [1 / 3, 2 / 3]).astype(np.float64)


def main_stage(a):
    torch.set_num_threads(a.threads)
    Ftr, NBtr, Ttr, Mtr, Fv, NBv, Tv, Mv, res_scenes, held = setup(a)
    fit = ~held
    mF, sF = Ftr[fit].mean(0), Ftr[fit].std(0) + 1e-3
    hr_thr = hr_thresholds(Ftr[fit])
    print(f"device {DEV}; fit scenes {len(np.unique(Mtr[fit, 0]))}, reserved {len(res_scenes)}; hr terciles {hr_thr}", flush=True)
    V = make_pairs(Fv, NBv, Tv, Mv, np.ones(len(Fv), bool), hr_thr)
    R = make_pairs(Ftr, NBtr, Ttr, Mtr, held, hr_thr, bins_only=True)
    print(f"val pairs {len(V.a)}, reserved pairs (in bins) {len(R.a)}", flush=True)
    jpath = os.path.join(a.out, "w0u_main.json")
    res = json.load(open(jpath)) if os.path.exists(jpath) else {}
    res.update({"device": DEV, "reserved_train_scenes": res_scenes.tolist(), "hr_terciles": hr_thr.tolist(),
                "n_val_pairs": int(len(V.a)), "n_reserved_pairs_in_bins": int(len(R.a)),
                "subset_sizes": {str(b): {sn: int((V.bins[b] & V.subs[sn]).sum()) for sn in SUBS} for b in BINS}})
    res.setdefault("arms", {})
    refs, refA = {}, {}
    kinds = ["lap1"] + [k for k in a.kinds if k != "lap1"]
    for kind in kinds:
        for seed in a.seeds:
            name = f"{kind}_s{seed}"
            t0 = time.time()
            net, tr_s = get_net(kind, seed, "main", a.out, Ftr, NBtr, Ttr, mF, sF, a.epochs, fit)
            P_val = predict(net, kind, Fv, NBv, Tv, V.a, V.k, mF, sF, DEV)
            P_res = predict(net, kind, Ftr, NBtr, Ttr, R.a, R.k, mF, sF, DEV)
            cal = calibrate(P_res, R, kind)
            ev, base = eval_model(kind, P_val, V, cal)
            if kind == "lap1":
                refs[seed] = {b: {n: ev["glob"][b][n] for n in ("idx", "err", "nll", "u")} for b in BINS}
            r = {"params": nparams(net), "train_s": tr_s, "calibration": cal_info(cal),
                 "tables": tables_for(ev, V, refs.get(seed) if kind != "lap1" else None)}
            if kind == "lap1":     # arm 2 (context calibration) vs arm 1 on the same model
                r["tables_ctx_vs_glob"] = {
                    m: {str(b): {sn: tables_for({m: {b: ev[m][b]}}, V, refs[seed], (m,))[m][str(b)].get(sn, {}).get("vs_lap1glob")
                                 for sn in SUBS} for b in BINS} for m in ("ctx", "ctxhr")}
                r["diag_turning"] = diag_turning(P_val, V, P_res, R, cal, ev)
            if spec(kind)["K"] > 1:
                r["diag_modes"] = diag_modes(P_val, V, ev)
            A = ade_fde(P_val, V)
            if kind == "lap1":
                refA[seed] = A
            r["ade_fde"] = ade_summary(A, refA.get(seed) if kind != "lap1" else None)
            r["eval_s"] = time.time() - t0 - tr_s
            res["arms"][name] = clean(r)
            print(f"{name} params {r['params']} train {tr_s:.0f}s eval {r['eval_s']:.0f}s | " + " ".join(
                f"{b}s err {r['tables']['glob'][str(b)]['all']['mean']:.2f} nll {r['tables']['glob'][str(b)]['all']['nll']:.2f} "
                f"c90 {r['tables']['glob'][str(b)]['all']['cov90']:.2f} turn {r['tables']['glob'][str(b)].get('turning', {}).get('cov90', float('nan')):.2f}"
                for b in BINS), flush=True)
            json.dump(res, open(jpath, "w"), indent=1)
            del P_val, P_res, cal, ev
            if DEV == "cuda":
                torch.cuda.empty_cache()


def loto_stage(a):
    """leave-one-town-out: train on the fit scenes of 3 towns, calibrate on their reserved scenes, evaluate on the
    held-out town (its val scenes, pooled over folds, paired with the 4-town model; and its train scenes)."""
    torch.set_num_threads(a.threads)
    Ftr, NBtr, Ttr, Mtr, Fv, NBv, Tv, Mv, res_scenes, held = setup(a)
    tos = town_of_scene(a.v1root)
    town_tr = np.array([tos[int(s)] for s in Mtr[:, 0]])
    town_v = np.array([tos[int(s)] for s in Mv[:, 0]])
    towns = sorted(set(town_tr))
    fit0 = ~held
    mF0, sF0 = Ftr[fit0].mean(0), Ftr[fit0].std(0) + 1e-3
    hr_thr = hr_thresholds(Ftr[fit0])          # same causal bin edges in every fold (fit on the 4-town fit set)
    V = make_pairs(Fv, NBv, Tv, Mv, np.ones(len(Fv), bool), hr_thr)
    V.town = town_v[V.a]
    jpath = os.path.join(a.out, "w0u_loto.json")
    res = json.load(open(jpath)) if os.path.exists(jpath) else {}
    res["towns_train_scenes"] = {t: int(len(np.unique(Mtr[town_tr == t, 0]))) for t in towns}
    res["towns_val_scenes"] = {t: int(len(np.unique(Mv[town_v == t, 0]))) for t in towns}
    res.setdefault("arms", {})

    def run(kind, seed, tag, fitmask, resmask, evsets):
        mF, sF = Ftr[fitmask].mean(0), Ftr[fitmask].std(0) + 1e-3
        net, tr_s = get_net(kind, seed, tag, a.out, Ftr, NBtr, Ttr, mF, sF, a.epochs, fitmask)
        R = make_pairs(Ftr, NBtr, Ttr, Mtr, resmask, hr_thr, bins_only=True)
        P_res = predict(net, kind, Ftr, NBtr, Ttr, R.a, R.k, mF, sF, DEV)
        cal = calibrate(P_res, R, kind)
        outs = {}
        for nm, (S, smask) in evsets.items():
            P = predict(net, kind, S.F, S.NB, S.T, S.a, S.k, mF, sF, DEV)
            ev, _ = eval_model(kind, P, S, cal, scene_ids=np.unique(S.scene[smask]), variants=("glob", "ctx"))
            outs[nm] = ev
        return outs, cal_info(cal), {"fit_scenes": int(len(np.unique(Mtr[fitmask, 0]))),
                                     "reserved_scenes": int(len(np.unique(Mtr[resmask, 0]))), "train_s": tr_s}

    for kind in a.kinds:
        for seed in a.seeds:
            name = f"{kind}_s{seed}"
            r = {"folds": {}}
            pooled = {m: {b: None for b in BINS} for m in ("glob", "ctx")}
            for t in towns:
                fitm = fit0 & (town_tr != t)
                resm = held & (town_tr != t)
                Tset = make_pairs(Ftr, NBtr, Ttr, Mtr, town_tr == t, hr_thr, bins_only=True)
                outs, ci, info = run(kind, seed, f"loto{t}", fitm, resm,
                                     {"val": (V, V.town == t), "train_town": (Tset, np.ones(len(Tset.a), bool))})
                r["folds"][t] = {"info": info, "calibration": ci, "val_town": tables_for(outs["val"], V),
                                 "train_town": tables_for(outs["train_town"], Tset)}
                for m in ("glob", "ctx"):
                    for b in BINS:
                        d = outs["val"][m][b]
                        if pooled[m][b] is None:
                            pooled[m][b] = {n: [v] for n, v in d.items()}
                        else:
                            for n, v in d.items():
                                pooled[m][b][n].append(v)
                print(f"{name} fold {t} done: " + " ".join(
                    f"{b}s c90 {r['folds'][t]['val_town']['glob'][str(b)].get('all', {}).get('cov90', float('nan')):.2f}/turn "
                    f"{r['folds'][t]['val_town']['glob'][str(b)].get('turning', {}).get('cov90', float('nan')):.2f}" for b in BINS), flush=True)
            for m in ("glob", "ctx"):
                for b in BINS:
                    d = {n: np.concatenate(v) for n, v in pooled[m][b].items()}
                    o = np.argsort(d["idx"])
                    pooled[m][b] = {n: v[o] for n, v in d.items()}
            # references on the same val pairs: the 4-town main model (120 fit scenes) and a size-matched 4-town control
            ref_main, _, _ = run(kind, seed, "main", fit0, held, {"val": (V, np.ones(len(V.a), bool))})
            rng = np.random.default_rng(1000 + seed)
            fit_sc = np.unique(Mtr[fit0, 0])
            ntown_fit = int(np.mean([len(np.unique(Mtr[fit0 & (town_tr != t), 0])) for t in towns]))
            drop = []
            per_town = {t: [s for s in fit_sc if tos[int(s)] == t] for t in towns}
            ndrop = len(fit_sc) - ntown_fit
            quota = [ndrop // len(towns) + (1 if i < ndrop % len(towns) else 0) for i in range(len(towns))]
            for t, q in zip(rng.permutation(towns), quota):
                drop += list(rng.choice(per_town[t], q, replace=False))
            keep_res = rng.choice(res_scenes, int(round(len(res_scenes) * 0.75)), replace=False)
            ref_ctl, ci_ctl, info_ctl = run(kind, seed, "ctl", fit0 & ~np.isin(Mtr[:, 0], drop), held & np.isin(Mtr[:, 0], keep_res),
                                            {"val": (V, np.ones(len(V.a), bool))})
            r["control_info"] = info_ctl
            r["pooled_unseen_town"] = {}
            for m in ("glob", "ctx"):
                r["pooled_unseen_town"][m] = {}
                for b in BINS:
                    d, dm, dc = pooled[m][b], ref_main["val"][m][b], ref_ctl["val"][m][b]
                    assert np.array_equal(d["idx"], dm["idx"]) and np.array_equal(d["idx"], dc["idx"])
                    sc = V.scene[d["idx"]]
                    r["pooled_unseen_town"][m][str(b)] = {}
                    for sn in SUBS:
                        sm = V.subs[sn][d["idx"]]
                        if sm.sum() == 0:
                            continue
                        o = {"unseen": summarize(d, sm), "seen_main": summarize(dm, sm), "seen_ctl": summarize(dc, sm)}
                        for rn, rr in (("main", dm), ("ctl", dc)):
                            o[f"unseen_minus_{rn}"] = {
                                "err": W.boot_diff(d["err"], rr["err"], sc, sm), "nll": W.boot_diff(d["nll"], rr["nll"], sc, sm),
                                "cov90": W.boot_diff((d["u"] <= .9).astype(float), (rr["u"] <= .9).astype(float), sc, sm),
                                "cov50": W.boot_diff((d["u"] <= .5).astype(float), (rr["u"] <= .5).astype(float), sc, sm)}
                        r["pooled_unseen_town"][m][str(b)][sn] = o
            res["arms"][name] = clean(r)
            json.dump(res, open(jpath, "w"), indent=1)
            p = r["pooled_unseen_town"]["glob"]
            print(f"{name} pooled: " + " ".join(f"{b}s c90 unseen {p[str(b)]['all']['unseen']['cov90']:.3f} ctl {p[str(b)]['all']['seen_ctl']['cov90']:.3f} "
                                              f"main {p[str(b)]['all']['seen_main']['cov90']:.3f}" for b in BINS), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["main", "loto", "diag"])
    ap.add_argument("train"); ap.add_argument("val"); ap.add_argument("v1root"); ap.add_argument("out")
    ap.add_argument("--kinds", nargs="+", default=["lap1", "gau1", "stu1", "lmix2", "lmix3", "gmix2", "gmix3", "mtp1", "mtp3"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1]); ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {"main": main_stage, "loto": loto_stage, "diag": diag_stage}[a.stage](a)


if __name__ == "__main__":
    main()
