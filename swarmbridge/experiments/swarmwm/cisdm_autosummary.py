"""Auto-generated numeric summary of the CISDM phase (written unattended by runs/swarmwm/scripts/cisdm_finish.sh).

Reads whatever result files exist and writes reports/phases/2026-12-15_cisdm/auto-summary.md: tables only, no
interpretation. The narrative report is written separately from these numbers.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
A5 = ROOT / "runs/swarmwm/a5"
PR = ROOT / "runs/swarmwm/a1/pref5"
OUT = ROOT / "reports/phases/2026-12-15_cisdm/auto-summary.md"
L = []


def j(p):
    return json.load(open(p)) if Path(p).exists() else None


def closed_table(tag):
    d = j(A5 / f"closed_{tag}.json")
    if d is None:
        return
    rows = dict(d["arms"])
    for src, keep in ((A5 / "oracle_design.json", lambda k: True),
                      (ROOT / "runs/swarmwm/planning3/p3base.json", lambda k: k.endswith("-Rc0.1") and k.startswith(("q3u", "q3uc"))),
                      (ROOT / "runs/swarmwm/planning3/p3a2.json", lambda k: k.startswith("greedy-objt-L") and k.endswith("Rc0.1-Osn7"))):
        e = j(src)
        if e:
            rows.update({k: v for k, v in e["arms"].items() if keep(k)})
    L.append(f"\n## A5 closed loop, 12 design scenes ({tag}; baselines from p3base / p3a2; ocl = O-closed, uses GT)\n")
    L.append("| arm | kbit/s per rx | AP | F1 | G2@p | G3@p | G4@p | far-false? |")
    L.append("|---|---|---|---|---|---|---|---|")
    for k, v in sorted(rows.items(), key=lambda kv: (kv[0].split("-T")[0].split("-L")[0], kv[1]["kbit_per_rx_s"])):
        g = v["recall_at_p_by_group"]
        L.append(f"| {k} | {v['kbit_per_rx_s']:.3f} | {v['AP']:.4f} | {v['F1']:.4f} | {g['G2']:.3f} | {g['G3']:.3f} | "
                 f"{g['G4']:.3f} | n_est {v.get('n_est', '')} |")


def matched_table(tag):
    d = j(A5 / f"matched_{tag}.json")
    if d is None:
        L.append(f"\n(matched_{tag}.json missing)\n")
        return
    L.append(f"\n## A5 matched-rate contrasts ({tag}): estimate [95% scene-bootstrap CI], 1000 resamples\n")
    L.append("| contrast @ kbit/s | AP | G3@p | G4@p | F1 |")
    L.append("|---|---|---|---|---|")
    for k, v in d["matched_rate"].items():
        f = lambda m: f"{v[m][0]:+.5f} [{v[m][1]:+.5f}, {v[m][2]:+.5f}]"
        L.append(f"| {k} | {f('AP')} | {f('G3_at_p')} | {f('G4_at_p')} | {f('F1')} |")


def offline_table(tag):
    d = j(A5 / f"offline_{tag}.json")
    if d is None or "cv" not in d:
        L.append(f"\n(offline_{tag}.json / cv missing)\n")
        return
    L.append(f"\n## A5 offline CV ({tag}; folds = offset pairs; U = dTP - dFP at s_op, per decision)\n")
    L.append("| model | norm. regret | top-1 | U per decision (oracle) | SEND/SKIP AUC | within-decision Spearman |")
    L.append("|---|---|---|---|---|---|")
    for k, v in d["cv"]["mean"].items():
        if isinstance(v, dict) and "norm_regret" in v:
            L.append(f"| {k} | {v['norm_regret']:.3f} | {v['top1']:.3f} | {v['U_sum_per_dec']:+.3f} ({v['oracle_U_per_dec']:.3f}) | "
                     f"{v.get('send_skip_auc', float('nan')):.3f} | {v.get('within_spearman', float('nan')):.3f} |")


def pref_tables():
    d = j(PR / "plan_analysis_main.json")
    if d is None:
        return
    P = d["points"]
    L.append("\n## PRef planning factorial (44 points, 5 blocks x 2000 episodes, seeds 18M)\n")
    L.append("| contrast | mean dJ | min | max | mean % dV | win / tie / loss (95% t, df 4) |")
    L.append("|---|---|---|---|---|---|")
    for c in ["TW-C0", "PRIV-C0", "M1o-C0", "M2o-C0", "M1c-C0", "M2c-C0", "C0c-C0", "C0-BEST", "C0c-BEST", "M1c-BEST",
              "M2c-BEST", "PRIV-BEST", "PRIV-C0c"]:
        v = np.array([o["contrasts"][c][0] for o in P.values() if c in o["contrasts"]])
        if not len(v):
            continue
        pc = [o["pct_dV"][c][0] for o in P.values() if c in o.get("pct_dV", {})]
        s = d["summary"].get(c, {}).get("all", {})
        L.append(f"| {c} | {v.mean():+.4f} | {v.min():+.4f} | {v.max():+.4f} | "
                 f"{(np.mean(pc) if pc else float('nan')):+.2f} | {s.get('win')}/{s.get('tie')}/{s.get('loss')} |")
    L.append("\nBy group (asymmetry | 0d sign):\n")
    for c in ["C0c-C0", "C0-BEST", "C0c-BEST", "M2c-C0"]:
        g = d["summary"].get(c, {})
        L.append(f"- {c}: " + "; ".join(f"{k} {v['win']}/{v['tie']}/{v['loss']}" for k, v in sorted(g.items()) if k != "all"))
    gr = [o["gap_recovery"] for o in P.values() if "gap_recovery" in o]
    if gr:
        L.append("\nGap recovery (J_arm - J_C0)/(J_PRIV - J_C0), median over points with PRIV - C0 > 0: " +
                 ", ".join(f"{a} {np.median([g[a] for g in gr if a in g]):.3f}" for a in ("TW", "M1o", "M2o", "M1c", "M2c", "C0c")))
    L.append("\nDecision time (ms) and sends per episode: " + ", ".join(
        f"{a} {np.mean([o['alloc'][a]['ms_per_decision'] for o in P.values()]):.1f} ms / "
        f"{np.mean([o['alloc'][a]['sends'] for o in P.values()]):.2f}" for a in ("C0", "C0c", "M2o", "M2c", "PRIV")))
    m = j(PR / "plan_mcvar_summary.json")
    if m:
        L.append(f"\n## PRef MC variance (best causal arm {m['best_arm']}; J(variant) - J(main, stream 31, M 256), 95% t)\n")
        L.append("| point / arm / variant | J | dJ vs main |")
        L.append("|---|---|---|")
        for k, v in sorted(m["rows"].items()):
            c = v["dJ_vs_main"]
            L.append(f"| {k} | {v['J']:.4f} | {c[0]:+.4f} [{c[1]:+.4f}, {c[2]:+.4f}] |")


def main():
    L.append("# CISDM auto-summary (numbers only, generated unattended)\n")
    L.append(f"Generated by `swarmbridge/experiments/swarmwm/cisdm_autosummary.py`. Status logs: "
             f"`runs/swarmwm/a5/post/status.log`, `runs/swarmwm/a1/pref5/post_status.log`.")
    for tag in ("round1", "round2"):
        offline_table(tag)
        closed_table(tag)
        matched_table(tag)
    pref_tables()
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(L)} lines)")


if __name__ == "__main__":
    main()
