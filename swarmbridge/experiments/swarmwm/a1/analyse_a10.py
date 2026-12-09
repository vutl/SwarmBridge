"""Analysis of the A1-0 screen: D1 (communication dependency), retention rho_r, D0 anchor, learning curves.

  .venv\\Scripts\\python.exe swarmbridge\\experiments\\swarmwm\\a1\\analyse_a10.py
Reads runs/swarmwm/a1/results/{pilot,screen}_*.json; writes runs/swarmwm/a1/a10_summary.json,
a10_table.csv, a10_curves.png, a10_pilot_curves.png.

Statistics: unit = training seed. Mean over seeds; 95% CIs by (i) stratified percentile bootstrap over seeds
(each arm resampled independently, 20,000 draws) and (ii) Welch t intervals. With 3 seeds the bootstrap interval is
too narrow (it can only take a few distinct values), so decisions use the Welch interval (more conservative).
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
OUT = os.path.join(ROOT, "runs", "swarmwm", "a1")
REGS = ["R1", "R3", "R5b4", "R5b1"]
STOCH = ["R3", "R5b4", "R5b1"]
COMM = ["obsshare", "learned"]
METRICS = ["ret", "success", "ep_len"]
RNG = np.random.default_rng(0)


def load(tag):
    res = {}
    for f in glob.glob(os.path.join(OUT, "results", f"{tag}_*.json")):
        d = json.load(open(f))
        res.setdefault((d["method"], d["regime"]), []).append(d)
    for k in res:
        res[k].sort(key=lambda d: d["seed"])
    return res


def random_policy(n=500):
    from agents import rollout, episode_metrics
    ro = rollout(None, "R0", np.arange(20000, 20000 + n), random_policy=True)
    m = episode_metrics(ro, None)
    return {k: float(np.mean(m[k])) for k in METRICS}


def welch_ci(a, b=None):
    a = np.asarray(a, float)
    if b is None:
        se = a.std(ddof=1) / np.sqrt(len(a))
        h = stats.t.ppf(0.975, len(a) - 1) * se
        return a.mean() - h, a.mean() + h
    b = np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if va + vb > 0 else 1
    h = stats.t.ppf(0.975, df) * np.sqrt(va + vb)
    d = a.mean() - b.mean()
    return d - h, d + h


def boot(fn, *arms, n=20000):
    arms = [np.asarray(a, float) for a in arms]
    draws = [a[RNG.integers(0, len(a), (n, len(a)))].mean(1) for a in arms]
    v = fn(*draws)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def final(res, method, train_reg, eval_reg=None, metric="ret"):
    runs = res.get((method, train_reg), [])
    return np.array([r["final"][eval_reg or train_reg][metric] for r in runs])


# ------------------------------------------------------------------ plotting (Pillow; matplotlib not installed)
COL = {"nocomm": (102, 102, 102), "obsshare": (37, 125, 224), "learned": (244, 114, 48), "refc": (0, 184, 148)}
LBL = {"nocomm": "IPPO-GRU no comm (R0)", "obsshare": "obs-sharing (7 b + 8 b hdr)",
       "learned": "learned comm (7 b + 8 b hdr)", "refc": "REF-C joint obs (reference)"}


def plot_curves(groups, titles, path, ylab="mean per-agent return (curve episodes)", ylim=(-0.85, -0.25),
                note="Mean per-agent return, 128 curve episodes; 3 seeds (1 for the pilot). Line = seed mean, band = min-max over seeds."):
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("arial.ttf", 15)
        fsm = ImageFont.truetype("arial.ttf", 13)
        fti = ImageFont.truetype("arialbd.ttf", 16)
    except OSError:
        font = fsm = fti = ImageFont.load_default()
    npan = len(groups)
    ncol = min(npan, 2)
    nrow = (npan + ncol - 1) // ncol
    PW, PH, ML, MR, MT, MB = 560, 330, 70, 20, 40, 50
    items = [m for m in ["nocomm", "obsshare", "learned", "refc", "reflstate"]
             if any(g.get(m) is not None for g in groups)]
    per_row = 3 if ncol >= 2 else 2
    legend_rows = (len(items) + per_row - 1) // per_row
    PW = PW if ncol >= 2 else 600
    W, H = ncol * PW, nrow * PH + 45 + 26 * legend_rows
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    xmax = max(max(c["env_steps"]) for g in groups for c in g.values() if c is not None)
    for p, (g, title) in enumerate(zip(groups, titles)):
        ox, oy = (p % ncol) * PW, (p // ncol) * PH
        x0, x1, y0, y1 = ox + ML, ox + PW - MR, oy + MT, oy + PH - MB
        d.text((x0, oy + 10), title, fill=(25, 25, 25), font=fti)
        sx = lambda v: x0 + (x1 - x0) * v / xmax  # noqa: E731
        sy = lambda v: y1 - (y1 - y0) * (v - ylim[0]) / (ylim[1] - ylim[0])  # noqa: E731
        span = ylim[1] - ylim[0]
        mag = 10 ** np.floor(np.log10(span / 6))
        ystep = min((m * mag for m in (1, 2, 2.5, 5, 10) if span / (m * mag) <= 7), default=10 * mag)
        for yv in np.arange(np.ceil(ylim[0] / ystep) * ystep, ylim[1] + 1e-9, ystep):
            d.line([(x0, sy(yv)), (x1, sy(yv))], fill=(232, 232, 232), width=1)
            d.text((x0 - 50, sy(yv) - 8), f"{yv:.2f}", fill=(102, 102, 102), font=fsm)
        step = 1_000_000 if xmax > 2_500_000 else 500_000
        for xv in np.arange(0, xmax + 1, step):
            d.line([(sx(xv), y1), (sx(xv), y1 + 4)], fill=(102, 102, 102))
            d.text((sx(xv) - 10, y1 + 7), f"{xv / 1e6:.1f}M" if step < 1e6 else f"{xv / 1e6:.0f}M",
                   fill=(102, 102, 102), font=fsm)
        d.line([(x0, y1), (x1, y1)], fill=(150, 150, 150))
        d.line([(x0, y0), (x0, y1)], fill=(150, 150, 150))
        d.text((x0 + (x1 - x0) // 2 - 30, y1 + 26), "env steps", fill=(102, 102, 102), font=fsm)
        for m, c in g.items():
            if c is None:
                continue
            xs, mu, lo, hi = c["env_steps"], c["mean"], c["min"], c["max"]
            if c.get("band", True) and len(lo):
                light = tuple(int(v + (255 - v) * 0.8) for v in COL[m])
                poly = [(sx(x), sy(v)) for x, v in zip(xs, hi)] + [(sx(x), sy(v)) for x, v in zip(xs[::-1], lo[::-1])]
                d.polygon(poly, fill=light)
        for m, c in g.items():
            if c is None:
                continue
            pts = [(sx(x), sy(np.clip(v, *ylim))) for x, v in zip(c["env_steps"], c["mean"])]
            d.line(pts, fill=COL[m], width=2, joint="curve")
    # legend
    ly = nrow * PH + 8
    for k, m in enumerate(items):
        if k % per_row == 0:
            lx = 20
            if k:
                ly += 26
        d.line([(lx, ly + 8), (lx + 28, ly + 8)], fill=COL[m], width=3)
        d.text((lx + 34, ly), LBL[m], fill=(25, 25, 25), font=font)
        lx += 34 + d.textlength(LBL[m], font=font) + 28
    d.text((20, H - 25), note, fill=(102, 102, 102), font=fsm)
    img.save(path)


def curve_stats(runs):
    if not runs:
        return None
    L = min(len(r["curve"]) for r in runs)
    xs = np.array([r["curve"][i]["env_steps"] for i in range(L) for r in runs[:1]], float)
    Y = np.array([[r["curve"][i]["ret"] for i in range(L)] for r in runs])
    return dict(env_steps=xs, mean=Y.mean(0), min=Y.min(0), max=Y.max(0))


def plateau(runs, frac=0.25):
    """Change of the seed-mean curve-return between the start and end of the last `frac` of the budget."""
    c = curve_stats(runs)
    if c is None:
        return None
    x = c["env_steps"]
    xm = x[-1] * (1 - frac)
    i0 = int(np.argmin(np.abs(x - xm)))
    a = c["mean"][max(0, i0 - 1):i0 + 2].mean()
    b = c["mean"][-3:].mean()
    return float(b - a)


def main():
    pilot, screen = load("pilot"), load("screen")
    rand = random_policy()
    summ = dict(random=rand)

    # ---------------- pilot: selection of the best comm family (pilot seed only)
    pil = {}
    for (m, r), runs in pilot.items():
        pil[f"{m}_{r}"] = {k: runs[0]["final"][r][k] for k in METRICS}
        pil[f"{m}_{r}"].update(sps=runs[0]["sps"], wall_s=runs[0]["wall_s"], plateau_last25=plateau(runs))
    summ["pilot"] = pil
    if ("obsshare", "R1") in pilot and ("learned", "R1") in pilot:
        best = max(COMM, key=lambda m: pilot[(m, "R1")][0]["final"]["R1"]["ret"])
    else:
        best = "obsshare"
    summ["best_comm_selected_on_pilot"] = best
    if pilot:
        plot_curves([{m: curve_stats(pilot.get((m, r), [])) for m, r in
                      [("nocomm", "R0"), ("obsshare", "R1"), ("learned", "R1"), ("refc", "R0")]}],
                    ["Pilot, seed 100 (R1 for comm methods)"], os.path.join(OUT, "a10_pilot_curves.png"))
    if not screen:
        json.dump(summ, open(os.path.join(OUT, "a10_summary.json"), "w"), indent=1)
        print(json.dumps(summ, indent=1))
        return

    # ---------------- per-condition table
    rows = []
    conds = [("nocomm", "R0", "R0"), ("refc", "R0", "R0")]
    for r in REGS:
        for m in COMM:
            conds.append((m, r, r))
    for r in STOCH + ["R0"]:
        for m in COMM:
            conds.append((m, "R1", r))     # TR-ideal: trained on R1, evaluated zero-shot in r
    for m, tr, ev in conds:
        runs = screen.get((m, tr), [])
        if not runs:
            continue
        row = dict(method=m, train=tr, eval=ev, n_seeds=len(runs))
        for k in METRICS:
            v = final(screen, m, tr, ev, k)
            row[k] = float(v.mean())
            row[k + "_seeds"] = [float(x) for x in v]
            lo, hi = welch_ci(v) if len(v) > 1 else (np.nan, np.nan)
            row[k + "_ci_t"] = [float(lo), float(hi)]
            row[k + "_ci_boot"] = list(boot(lambda a: a, v)) if len(v) > 1 else [np.nan, np.nan]
        fr = runs[0]["final"][ev]
        for k in ["bits_total_per_agent_step", "bits_payload_per_agent_step", "delivered_frac", "age_mean", "age_p90"]:
            if k in fr:
                row[k] = float(np.mean([r["final"][ev][k] for r in runs]))
        row["sps"] = float(np.mean([r["sps"] for r in runs]))
        row["wall_s"] = float(np.mean([r["wall_s"] for r in runs]))
        row["plateau_last25"] = plateau(runs) if tr == ev else None
        rows.append(row)
    summ["table"] = rows
    with open(os.path.join(OUT, "a10_table.csv"), "w") as f:
        f.write("method,train,eval,n,ret,ret_lo_t,ret_hi_t,success,ep_len,bits_total,age_mean,age_p90,deliv,plateau\n")
        for r in rows:
            f.write(f"{r['method']},{r['train']},{r['eval']},{r['n_seeds']},{r['ret']:.4f},{r['ret_ci_t'][0]:.4f},"
                    f"{r['ret_ci_t'][1]:.4f},{r['success']:.4f},{r['ep_len']:.3f},"
                    f"{r.get('bits_total_per_agent_step', 0):.2f},{r.get('age_mean', float('nan')):.3f},"
                    f"{r.get('age_p90', float('nan')):.2f},{r.get('delivered_frac', float('nan')):.3f},"
                    f"{r['plateau_last25'] if r['plateau_last25'] is not None else ''}\n")

    # ---------------- D1
    J0 = final(screen, "nocomm", "R0")
    d1 = {}
    for label, m in [("primary_preselected_" + best, best)] + [("sensitivity_" + c, c) for c in COMM if c != best]:
        J1 = final(screen, m, "R1")
        if len(J1) < 2 or len(J0) < 2:
            continue
        dv = J1.mean() - J0.mean()
        denom = J1.mean() - rand["ret"]
        ci_t = welch_ci(J1, J0)
        ci_b = boot(lambda a, b: a - b, J1, J0)
        ratio = dv / denom
        ratio_ci = boot(lambda a, b: (a - b) / (a - rand["ret"]), J1, J0)
        if ci_t[0] > 0 and ratio >= 0.10:
            verdict = "PASS (dependency detected, ratio >= 0.10, CI excludes 0)"
        elif ci_t[0] > 0:
            verdict = "DROP (dependency detected but ratio < 0.10)"
        else:
            verdict = "INSUFFICIENT EVIDENCE (CI of dV includes 0)"
        d1[label] = dict(method=m, J_R1=float(J1.mean()), J_R0=float(J0.mean()), J_rand=rand["ret"], dV=float(dv),
                         dV_ci_welch=[float(x) for x in ci_t], dV_ci_boot=ci_b, ratio=float(ratio),
                         ratio_ci_boot=ratio_ci, verdict=verdict)
    # optimistic max over families on the confirmatory seeds
    j1max = max(COMM, key=lambda m: final(screen, m, "R1").mean() if len(final(screen, m, "R1")) else -9)
    d1["optimistic_max_over_families"] = dict(method=j1max, note="selection on the same seeds (optimistic)")
    # same contrasts for success rate and episode length (secondary)
    for k in ["success", "ep_len"]:
        J1 = final(screen, best, "R1", metric=k)
        J0k = final(screen, "nocomm", "R0", metric=k)
        if len(J1) > 1:
            d1[f"secondary_{k}"] = dict(R1=float(J1.mean()), R0=float(J0k.mean()), diff=float(J1.mean() - J0k.mean()),
                                        ci_welch=[float(x) for x in welch_ci(J1, J0k)])
    jc = final(screen, "refc", "R0")
    if len(jc) > 1:
        d1["refc"] = dict(J=float(jc.mean()), ci_t=[float(x) for x in welch_ci(jc)],
                          refc_minus_R1best=float(jc.mean() - final(screen, best, "R1").mean()),
                          ci_welch=[float(x) for x in welch_ci(jc, final(screen, best, "R1"))])
    summ["D1"] = d1

    # ---------------- retention rho_r = (J_r - J_R0) / dV
    ret = {}
    for m in COMM:
        J1 = final(screen, m, "R1")
        if len(J1) < 2:
            continue
        for r in STOCH:
            for cond, tr in [("TR-match", r), ("TR-ideal", "R1")]:
                Jr = final(screen, m, tr, r)
                if len(Jr) < 2:
                    continue
                dv_m = J1.mean() - J0.mean()
                rho = (Jr.mean() - J0.mean()) / dv_m
                rho_ci = boot(lambda a, b, c: (a - b) / (c - b), Jr, J0, J1)
                ret[f"{m}|{cond}|{r}"] = dict(rho=float(rho), rho_ci_boot=rho_ci, J_r=float(Jr.mean()),
                                              loss_vs_R1=float(J1.mean() - Jr.mean()),
                                              loss_ci_welch=[float(x) for x in welch_ci(J1, Jr)])
    summ["retention"] = ret
    # primary retention (pre-selected family, TR-match) + D2 reading
    prim = {r: ret.get(f"{best}|TR-match|{r}", {}).get("rho") for r in STOCH}
    bestbase = {}
    for r in STOCH:
        cands = [(k, v["rho"]) for k, v in ret.items() if k.endswith("|" + r)]
        if cands:
            bestbase[r] = max(cands, key=lambda kv: kv[1])
    summ["retention_primary"] = prim
    summ["retention_best_baseline_optimistic"] = bestbase

    # ---------------- D0 anchor (IC3Net paper: avg steps 5x5 n=3: IRIC 16.5, CommNet 9.1, IC3Net 8.9)
    summ["D0"] = dict(ours_ep_len_nocomm=float(final(screen, "nocomm", "R0", metric="ep_len").mean()),
                      ours_ep_len_obsshare_R1=float(final(screen, "obsshare", "R1", metric="ep_len").mean())
                      if len(final(screen, "obsshare", "R1")) else None,
                      ours_ep_len_learned_R1=float(final(screen, "learned", "R1", metric="ep_len").mean())
                      if len(final(screen, "learned", "R1")) else None,
                      ic3net_paper=dict(IRIC=16.5, IC=16.4, CommNet=9.1, IC3Net=8.9))

    # ---------------- curves
    groups, titles = [], []
    for r in REGS:
        g = {"nocomm": curve_stats(screen.get(("nocomm", "R0"), [])),
             "obsshare": curve_stats(screen.get(("obsshare", r), [])),
             "learned": curve_stats(screen.get(("learned", r), [])),
             "refc": curve_stats(screen.get(("refc", "R0"), []))}
        groups.append(g)
        titles.append({"R1": "R1 ideal (lag 1)", "R3": "R3 i.i.d. loss p = 0.3",
                       "R5b4": "R5 Gilbert-Elliott, burst 4, loss 0.3",
                       "R5b1": "R5 Gilbert-Elliott, burst 1, loss 0.3"}[r] + " (comm: TR-match)")
    plot_curves(groups, titles, os.path.join(OUT, "a10_curves.png"))
    json.dump(summ, open(os.path.join(OUT, "a10_summary.json"), "w"), indent=1)
    print(json.dumps({k: summ[k] for k in ["random", "best_comm_selected_on_pilot", "D1", "retention_primary",
                                           "retention_best_baseline_optimistic", "D0"]}, indent=1))
    for r in rows:
        print(f"{r['method']:9s} {r['train']:5s}->{r['eval']:5s} n={r['n_seeds']} ret={r['ret']:.4f} "
              f"[{r['ret_ci_t'][0]:.4f},{r['ret_ci_t'][1]:.4f}] succ={r['success']:.3f} len={r['ep_len']:.2f} "
              f"bits={r.get('bits_total_per_agent_step', 0):.1f} age={r.get('age_mean', float('nan')):.2f} "
              f"plat={r['plateau_last25']}")


if __name__ == "__main__":
    main()
