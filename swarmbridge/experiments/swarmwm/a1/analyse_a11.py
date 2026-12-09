"""Analysis for A1-1 (moving-prey Predator-Prey, Discovery-lite). Same statistics and rules as analyse_a10.py:
unit = training seed; Welch t intervals for decisions; stratified percentile bootstrap shown for completeness.

  .venv\\Scripts\\python.exe swarmbridge\\experiments\\swarmwm\\a1\\analyse_a11.py --tag mp10 --pilot mppilot10 --p-move 1.0
  .venv\\Scripts\\python.exe swarmbridge\\experiments\\swarmwm\\a1\\analyse_a11.py --tag disc --pilot discpilot --env disc
Writes runs/swarmwm/a1/a11_<tag>_summary.json, a11_<tag>_table.csv, a11_<tag>_curves.png, a11_<tag>_pilot_curves.png.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyse_a10 as A  # noqa: E402
from analyse_a10 import load, welch_ci, boot, final, curve_stats, plateau, OUT  # noqa: E402

A.COL["reflstate"] = (106, 76, 226)
A.LBL["reflstate"] = "REF-L-state (obs-sharing + true GE state)"
COMM = ["obsshare", "learned"]
STOCH = ["R3", "R5b4", "R5b1"]
REGS = ["R1", "R3", "R5b4", "R5b1"]
TITLE = {"R1": "R1 ideal (lag 1)", "R3": "R3 i.i.d. loss p = 0.3", "R5b4": "R5 GE burst 4, loss 0.3",
         "R5b1": "R5 GE burst 1, loss 0.3"}


def random_policy(env, p_move, n=500):
    from agents import rollout, episode_metrics
    kw = dict(env_name="disc") if env == "disc" else dict(p_move=p_move)
    ro = rollout(None, "R0", np.arange(20000, 20000 + n), random_policy=True, **kw)
    m = episode_metrics(ro, None)
    return {k: float(np.mean(m[k])) for k in ["ret", "success", "ep_len", "covered"]}


def stats_row(res, m, tr, ev, metrics):
    runs = res.get((m, tr), [])
    row = dict(method=m, train=tr, eval=ev, n_seeds=len(runs))
    for k in metrics:
        v = final(res, m, tr, ev, k)
        row[k] = float(v.mean())
        row[k + "_seeds"] = [float(x) for x in v]
        row[k + "_ci_t"] = [float(x) for x in welch_ci(v)] if len(v) > 1 else [np.nan, np.nan]
    fr = runs[0]["final"][ev]
    for k in ["bits_total_per_agent_step", "bits_payload_per_agent_step", "delivered_frac", "age_mean", "age_p90"]:
        if k in fr:
            row[k] = float(np.mean([r["final"][ev][k] for r in runs]))
    row["sps"] = float(np.mean([r["sps"] for r in runs]))
    row["wall_s"] = float(np.mean([r["wall_s"] for r in runs]))
    row["plateau_last25"] = plateau(runs) if tr == ev else None
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--pilot", required=True)
    ap.add_argument("--env", default="pp")
    ap.add_argument("--p-move", type=float, default=0.0)
    args = ap.parse_args()
    metrics = ["ret", "success", "ep_len"] if args.env == "pp" else ["ret", "covered"]
    pilot, screen = load(args.pilot), load(args.tag)
    rand = random_policy(args.env, args.p_move)
    summ = dict(tag=args.tag, env=args.env, p_move=args.p_move, random=rand)
    pre = os.path.join(OUT, f"a11_{args.tag}")
    ylim = (-0.85, -0.25) if args.env == "pp" else None
    note = ("Mean per-agent return, %d curve episodes. Line = seed mean, band = min-max over seeds."
            % (128 if args.env == "pp" else 64))

    # ---------------- pilot
    pil = {}
    for (m, r), runs in pilot.items():
        pil[f"{m}_{r}"] = {k: runs[0]["final"][r][k] for k in metrics}
        pil[f"{m}_{r}"].update(sps=runs[0]["sps"], wall_s=runs[0]["wall_s"], plateau_last25=plateau(runs))
    summ["pilot"] = pil
    have = [m for m in COMM if (m, "R1") in pilot]
    best = max(have, key=lambda m: pilot[(m, "R1")][0]["final"]["R1"]["ret"]) if have else "obsshare"
    summ["best_comm_selected_on_pilot"] = best

    def ylim_for(groups):
        if ylim:
            return ylim
        vals = [v for g in groups for c in g.values() if c is not None for v in np.r_[c["min"], c["max"]]]
        lo, hi = min(vals), max(vals)
        pad = 0.05 * (hi - lo + 1e-9)
        return (lo - pad, hi + pad)

    if pilot:
        g = [{m: curve_stats(pilot.get((m, r), [])) for m, r in
              [("nocomm", "R0"), ("obsshare", "R1"), ("learned", "R1"), ("refc", "R0")]}]
        A.plot_curves(g, [f"Pilot seed 100, {args.tag} (R1 for comm methods)"], pre + "_pilot_curves.png",
                      ylim=ylim_for(g), note=note)
    if not screen:
        json.dump(summ, open(pre + "_summary.json", "w"), indent=1)
        print(json.dumps(summ, indent=1))
        return

    # ---------------- table
    conds = [("nocomm", "R0", "R0"), ("refc", "R0", "R0")]
    conds += [(m, r, r) for r in REGS for m in COMM]
    conds += [("reflstate", "R5b4", "R5b4")]
    conds += [(m, "R1", r) for r in STOCH + ["R0"] for m in COMM]
    rows = [stats_row(screen, m, tr, ev, metrics) for m, tr, ev in conds if screen.get((m, tr))]
    summ["table"] = rows
    with open(pre + "_table.csv", "w") as f:
        f.write("method,train,eval,n," + ",".join(f"{k},{k}_lo,{k}_hi" for k in metrics) +
                ",bits_total,age_mean,age_p90,deliv,plateau\n")
        for r in rows:
            f.write(f"{r['method']},{r['train']},{r['eval']},{r['n_seeds']}," +
                    ",".join(f"{r[k]:.4f},{r[k + '_ci_t'][0]:.4f},{r[k + '_ci_t'][1]:.4f}" for k in metrics) +
                    f",{r.get('bits_total_per_agent_step', 0):.2f},{r.get('age_mean', float('nan')):.3f},"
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
        ci_t = welch_ci(J1, J0)
        ratio = dv / (J1.mean() - rand["ret"])
        if ci_t[0] > 0 and ratio >= 0.10:
            verdict = "PASS (c): CI excludes 0 and ratio >= 0.10"
        elif ci_t[0] > 0:
            verdict = "DROP (a): dependency detected but ratio < 0.10"
        elif ci_t[1] < 0:
            verdict = "comm worse than no-comm (CI below 0): no dependency usable for A on this evidence"
        else:
            verdict = "INSUFFICIENT EVIDENCE (b): CI of dV includes 0"
        d1[label] = dict(method=m, J_R1=float(J1.mean()), J_R0=float(J0.mean()), J_rand=rand["ret"], dV=float(dv),
                         dV_ci_welch=[float(x) for x in ci_t], dV_ci_boot=boot(lambda a, b: a - b, J1, J0),
                         ratio=float(ratio),
                         ratio_ci_boot=boot(lambda a, b: (a - b) / (a - rand["ret"]), J1, J0), verdict=verdict)
    jc = final(screen, "refc", "R0")
    if len(jc) > 1 and len(final(screen, best, "R1")) > 1:
        d1["refc"] = dict(J=float(jc.mean()), ci_t=[float(x) for x in welch_ci(jc)],
                          refc_minus_R1best=float(jc.mean() - final(screen, best, "R1").mean()),
                          ci_welch=[float(x) for x in welch_ci(jc, final(screen, best, "R1"))],
                          refc_minus_R0=float(jc.mean() - J0.mean()),
                          refc_minus_R0_ci=[float(x) for x in welch_ci(jc, J0)])
    summ["D1"] = d1

    # ---------------- retention and contrasts
    ret = {}
    for m in COMM:
        J1 = final(screen, m, "R1")
        if len(J1) < 2:
            continue
        dv_m = J1.mean() - J0.mean()
        for r in STOCH:
            for cond, tr in [("TR-match", r), ("TR-ideal", "R1")]:
                Jr = final(screen, m, tr, r)
                if len(Jr) < 2:
                    continue
                ret[f"{m}|{cond}|{r}"] = dict(
                    rho=float((Jr.mean() - J0.mean()) / dv_m), rho_ci_boot=boot(lambda a, b, c: (a - b) / (c - b), Jr, J0, J1),
                    J_r=float(Jr.mean()), loss_vs_R1=float(J1.mean() - Jr.mean()),
                    loss_ci_welch=[float(x) for x in welch_ci(J1, Jr)], loss_frac_dV=float((J1.mean() - Jr.mean()) / dv_m))
    summ["retention"] = ret
    con = {}
    for m in COMM:
        a, b = final(screen, m, "R5b1"), final(screen, m, "R5b4")
        if len(a) > 1 and len(b) > 1:
            con[f"{m}: burst cost R5b1-R5b4"] = dict(d=float(a.mean() - b.mean()), ci=[float(x) for x in welch_ci(a, b)])
        a, b = final(screen, m, "R5b4"), final(screen, m, "R1", "R5b4")
        if len(a) > 1 and len(b) > 1:
            con[f"{m}: R5b4 TR-match - TR-ideal"] = dict(d=float(a.mean() - b.mean()), ci=[float(x) for x in welch_ci(a, b)])
    ls = final(screen, "reflstate", "R5b4")
    if len(ls) > 1:
        dvb = final(screen, best, "R1").mean() - J0.mean()
        for m in COMM:
            b = final(screen, m, "R5b4")
            if len(b) > 1:
                con[f"REF-L-state - {m} (R5b4, TR-match)"] = dict(
                    d=float(ls.mean() - b.mean()), ci=[float(x) for x in welch_ci(ls, b)],
                    frac_dV_best=float((ls.mean() - b.mean()) / dvb))
        cands = [(m, final(screen, m, "R5b4").mean()) for m in COMM if len(final(screen, m, "R5b4"))]
        if cands:
            mb, jb = max(cands, key=lambda x: x[1])
            con["REF-L-state - best baseline (R5b4)"] = dict(best=mb, d=float(ls.mean() - jb),
                                                             frac_dV_best=float((ls.mean() - jb) / dvb),
                                                             ci=[float(x) for x in welch_ci(ls, final(screen, mb, "R5b4"))])
    summ["contrasts"] = con

    # ---------------- curves
    groups, titles = [], []
    for r in REGS:
        g = {"nocomm": curve_stats(screen.get(("nocomm", "R0"), [])),
             "obsshare": curve_stats(screen.get(("obsshare", r), [])),
             "learned": curve_stats(screen.get(("learned", r), [])),
             "refc": curve_stats(screen.get(("refc", "R0"), []))}
        if r == "R5b4":
            g["reflstate"] = curve_stats(screen.get(("reflstate", "R5b4"), []))
        if any(v is not None for k, v in g.items() if k in COMM):
            groups.append(g)
            titles.append(TITLE[r] + " (comm: TR-match)")
    if groups:
        A.plot_curves(groups, titles, pre + "_curves.png", ylim=ylim_for(groups), note=note)
    json.dump(summ, open(pre + "_summary.json", "w"), indent=1)
    print(json.dumps({k: summ[k] for k in ["random", "best_comm_selected_on_pilot", "D1", "contrasts"]}, indent=1))
    for k, v in ret.items():
        print(f"{k:26s} rho={v['rho']:.3f} [{v['rho_ci_boot'][0]:.2f},{v['rho_ci_boot'][1]:.2f}] "
              f"loss={v['loss_vs_R1']:.4f} [{v['loss_ci_welch'][0]:.4f},{v['loss_ci_welch'][1]:.4f}]")
    for r in rows:
        print(f"{r['method']:9s} {r['train']:5s}->{r['eval']:5s} n={r['n_seeds']} " +
              " ".join(f"{k}={r[k]:.3f}[{r[k + '_ci_t'][0]:.3f},{r[k + '_ci_t'][1]:.3f}]" for k in metrics) +
              f" bits={r.get('bits_total_per_agent_step', 0):.0f} age={r.get('age_mean', float('nan')):.2f} plat={r['plateau_last25']}")


if __name__ == "__main__":
    main()
