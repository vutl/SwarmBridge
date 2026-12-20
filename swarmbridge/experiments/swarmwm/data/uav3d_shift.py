"""Distribution shift of the new UAV3D rows (2-5) vs row 1 on the per-scene train descriptors of uav3d_audit.py
(full-pool mode). Per descriptor: mean/sd of row1 vs rows 2-5 (all towns and per town), standardised difference
(rows2-5 minus row1, in row-1 sd units), Mann-Whitney p; plus per town x row means of the key descriptors (density,
speed, recall, visibility, FP, G-group shares incl. G4). Train scenes only (the audit never describes val/test).
usage: python -I uav3d_shift.py <uav3d_coverage_full.json> <out.json>
"""
import collections
import json
import sys

import numpy as np
from scipy.stats import mannwhitneyu

KEYS = ["obj_per_frame", "distinct_obj", "speed_med", "speed_p90", "moving_share", "recall_uav_mean", "vis0", "vis1",
        "vis2p", "union_recall", "fp_per_uav_frame", "g1", "g3p", "g4", "g5", "never_own_but_other", "duration_s",
        "bad_ids"]


def summ(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    out = dict(row1=dict(mean=float(a.mean()), sd=float(a.std(ddof=1)), n=len(a)),
               rows2_5=dict(mean=float(b.mean()), sd=float(b.std(ddof=1)), n=len(b)))
    out["std_diff"] = float((b.mean() - a.mean()) / (a.std(ddof=1) + 1e-12))
    out["mw_p"] = float(mannwhitneyu(a, b).pvalue) if len(a) > 1 and len(b) > 1 else None
    return out


def main(inp, outp, keys=None):
    global KEYS
    KEYS = keys or KEYS
    per = json.load(open(inp))["per_scene"]
    town = {s: v["row"].split("_")[0] for s, v in per.items()}
    rowi = {s: int(v["row"].split("_row")[1]) for s, v in per.items()}
    res = dict(n_scenes=len(per), by_row=dict(collections.Counter(v["row"] for v in per.values())), all={}, per_town={},
               town_row_means={})
    for k in KEYS:
        res["all"][k] = summ([per[s][k] for s in per if rowi[s] == 1], [per[s][k] for s in per if rowi[s] > 1])
    for t in sorted(set(town.values())):
        res["per_town"][t] = {k: summ([per[s][k] for s in per if town[s] == t and rowi[s] == 1],
                                      [per[s][k] for s in per if town[s] == t and rowi[s] > 1]) for k in KEYS}
    rows = sorted({v["row"] for v in per.values()})
    for r in rows:
        ss = [s for s in per if per[s]["row"] == r]
        res["town_row_means"][r] = {k: float(np.mean([per[s][k] for s in ss])) for k in KEYS} | {"n": len(ss)}
    json.dump(res, open(outp, "w"), indent=1)
    print(f"{'key':20s} {'row1':>14s} {'rows2-5':>14s} {'sdiff':>6s} {'mw_p':>7s}")
    for k in KEYS:
        r = res["all"][k]
        print(f"{k:20s} {r['row1']['mean']:7.3f}±{r['row1']['sd']:<6.3f} {r['rows2_5']['mean']:7.3f}±{r['rows2_5']['sd']:<6.3f}"
              f" {r['std_diff']:6.2f} {r['mw_p']:7.3g}")
    for k in ("g4", "obj_per_frame", "speed_med"):
        if k in KEYS:
            print(f"{k} by town/row:", {r: round(v[k], 3) for r, v in res["town_row_means"].items()})


if __name__ == "__main__":
    main(*sys.argv[1:3])
