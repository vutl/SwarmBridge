"""G-W2 evaluator cross-check: score nuScenes-format tracking JSONs with the fast evaluator (evalfast.py) and compare
with the official UAV3D TrackingEval numbers (official.py eval / pooled outputs).

Usage: python -I xcheck.py <gt.pkl> <scenes.txt> <out.json> --official OFF.json [OFF2.json ...] --pooled POOLED.json
         --runs NAME=J0,J1,J2,J3,J4 ...      (per-UAV entries in the official JSON are named NAME_uav{j})
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalfast as EF  # noqa: E402

KEYS = ("amota", "amotp", "mota", "motp", "recall", "ids", "frag", "tp", "fp", "fn", "gt")


def frames_from_json(path, sc):
    res = json.load(open(path))["results"]
    tid = {}
    out = []
    for tok in sc["tokens"]:
        out.append([(tid.setdefault(b["tracking_id"], len(tid)), b["translation"][0], b["translation"][1],
                     b["tracking_score"], 0) for b in res[tok]])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gt"); ap.add_argument("scenes"); ap.add_argument("out")
    ap.add_argument("--official", nargs="*", default=[]); ap.add_argument("--pooled", nargs="*", default=[])
    ap.add_argument("--runs", nargs="+")
    a = ap.parse_args()
    G = EF.load_gt(a.gt)
    scenes = [s.strip() for s in open(a.scenes) if s.strip()]
    off = {}
    for p in a.official:
        off.update(json.load(open(p)))
    poo = {}
    for p in a.pooled:
        poo.update(json.load(open(p)))
    res = {}
    for spec in a.runs:
        name, paths = spec.split("=", 1)
        ev = EF.ArmEval()
        paths = paths.split(",")
        for j, p in enumerate(paths):
            for s in scenes:
                ev.add((s, j), frames_from_json(p, G[s]), G[s], diag=False)
        r = {}
        for j in range(len(paths)):
            fast = ev.pooled([(s, j) for s in scenes])[0]
            o = off.get(f"{name}_uav{j}")
            r[f"uav{j}"] = {"fast": {k: fast.get(k) for k in KEYS},
                            "official": {k: o.get(k) for k in KEYS} if o else None}
            if o:
                r[f"uav{j}"]["max_abs_diff"] = {k: abs(fast[k] - o[k]) for k in KEYS if o.get(k) is not None and k in fast}
        fast = ev.pooled([(s, j) for s in scenes for j in range(len(paths))])[0]
        o = poo.get(name)
        r["pooled"] = {"fast": {k: fast.get(k) for k in KEYS}, "official": {k: o.get(k) for k in KEYS} if o else None}
        if o:
            r["pooled"]["max_abs_diff"] = {k: abs(fast[k] - o[k]) for k in KEYS if o.get(k) is not None and k in fast}
        res[name] = r
        for k2, v in r.items():
            print(name, k2, "fast", json.dumps({k: round(x, 4) if isinstance(x, float) else x for k, x in v["fast"].items()}))
            if v.get("official"):
                print(name, k2, "offi", json.dumps({k: round(x, 4) if isinstance(x, float) else x for k, x in v["official"].items()}))
                print(name, k2, "maxdiff", max(v["max_abs_diff"].values()))
    json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
