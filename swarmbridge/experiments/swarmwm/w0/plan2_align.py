"""Objective-to-metric alignment for planner v2 (diagnostic; GT only in scoring).
Reads per-arm action jsons with rhat / rgt / gospa_reach (p2b, p2c) and per-arm AP / G4 from the run jsons.
usage: python plan2_align.py <out.json> <actions_dir>... --runs <run.json>...
"""
import glob
import json
import sys

import numpy as np
from scipy.stats import spearmanr

args = sys.argv[1:]
out = args[0]
k = args.index("--runs")
dirs, runs = args[1:k], args[k + 1:]
metric = {}
for r in runs:
    for a, v in json.load(open(r))["arms"].items():
        metric[a] = dict(kbit=v["kbit_per_rx_s"], AP=v["AP"], G4=v["recall_at_p_by_group"]["G4"],
                         G3=v["recall_at_p_by_group"]["G3"], F1=v["F1"])
per = {}
for d in dirs:
    for f in glob.glob(f"{d}/*.json"):
        j = json.load(open(f))
        if "rhat" not in j:
            continue
        per.setdefault(j["arm"], {})[j["scene"]] = j
res = dict(arms={}, frame_level={}, arm_level={})
rows = []
for a, sc in sorted(per.items()):
    rh = np.concatenate([s["rhat"] for s in sc.values()])
    rg = np.concatenate([s["rgt"] for s in sc.values()])
    P = np.concatenate([np.asarray(s["gospa_reach"], float) for s in sc.values()])
    n, mi, fa, lo, ne = P.sum(0)
    F = len(P)
    g = (2 * mi + 2 * fa + lo) / n                       # GOSPA (c=4, alpha=2) per reachable GT
    g_nofar = (2 * mi + 2 * ne + lo) / n                # same, ignoring far-from-any-GT estimates
    # frame-level: Spearman between rhat and per-frame reachable GOSPA (normalised) within the arm
    pf = np.where(P[:, 0] > 0, (2 * P[:, 1] + 2 * P[:, 2] + P[:, 3]) / np.maximum(P[:, 0], 1), np.nan)
    ok = ~np.isnan(pf)
    rho = float(spearmanr(rh[ok], pf[ok])[0])
    res["arms"][a] = dict(scenes=len(sc), rhat=float(rh.mean()), rgt=float(rg.mean()), gospa_reach=float(g),
                          gospa_reach_nofar=float(g_nofar), missed=float(mi / n), false_per_frame=float(fa / F),
                          false_near_per_frame=float(ne / F), false_far_per_frame=float((fa - ne) / F),
                          loc_per_match=float(lo / max(n - mi, 1)), spearman_rhat_vs_frame_gospa=rho,
                          **metric.get(a, {}))
    rows.append(a)
A = [a for a in rows if a in metric]
for key in ("rhat", "gospa_reach", "gospa_reach_nofar", "missed", "false_far_per_frame"):
    x = [res["arms"][a][key] for a in A]
    res["arm_level"][key] = {m: float(spearmanr(x, [metric[a][m] for a in A])[0]) for m in ("AP", "G4", "G3", "F1")}
json.dump(res, open(out, "w"), indent=1)
print(f"{'arm':26s} {'kbit':>6s} {'AP':>8s} {'G4':>6s} {'rhat':>6s} {'gospaR':>7s} {'noFar':>6s} {'miss':>6s} "
      f"{'fNear':>6s} {'fFar':>6s} {'loc':>5s} {'rho_f':>6s}")
for a in sorted(A, key=lambda a: metric[a]["kbit"]):
    v = res["arms"][a]
    print(f"{a:26s} {v['kbit']:6.3f} {v['AP']:8.5f} {v['G4']:6.3f} {v['rhat']:6.4f} {v['gospa_reach']:7.4f} "
          f"{v['gospa_reach_nofar']:6.4f} {v['missed']:6.4f} {v['false_near_per_frame']:6.2f} "
          f"{v['false_far_per_frame']:6.2f} {v['loc_per_match']:5.3f} {v['spearman_rhat_vs_frame_gospa']:6.3f}")
print("arm-level Spearman (lower risk should mean higher metric -> expect negative):")
for k_, v in res["arm_level"].items():
    print(f"  {k_:20s} " + " ".join(f"{m} {c:+.3f}" for m, c in v.items()))
