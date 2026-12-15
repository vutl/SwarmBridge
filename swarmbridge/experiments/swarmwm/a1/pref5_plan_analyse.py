"""Analysis of the A-D planning factorial (prereg 2026-12-15_cisdm/pref-transition-prereg.md sections 5-7).

Reads runs/swarmwm/a1/pref5/plan_main.jsonl (one line per point x arm x block). It works on partial files: a point
is analysed once every arm it needs has all 5 blocks.

Per point, it reports:
- J for every arm;
- paired block contrasts (same seeds) arm - C0, arm - BEST and PRIV - arm, with a 95% t interval over the 5 block
  means (df 4);
- the same contrasts as % of dV = J(REFC) - J(nocomm);
- gap recovery (J_arm - J_C0) / (J_PRIV - J_C0), only where the PRIV - C0 interval excludes 0;
- allocation (sends, fast/slow, budget left at t = 10/20/30) and decision wall time.

Sanity comparison (not an identity check): 0d ran its confirmatory blocks on seeds 11,000,000 + ..., while this
factorial uses fresh seeds 18,000,000 + ... (prereg s5). C0 is the same planner as 0d ROLL1, so only the point-level
means should agree to within seed noise. (An earlier version wrongly asserted block identity.)

Groups (the 0d reading, computed mechanically, not hand-picked):
- 0d sign of ROLL1 - best classical from the 0d confirmatory blocks: win / loss / tie (95% CI);
- asymmetry class from hx / hy: symmetric (1), moderate (2), strong (>= 4), mirror (< 1).

Output: runs/swarmwm/a1/pref5/plan_analysis.json, and a table on stdout.
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
RES = os.path.join(ROOT, "runs", "swarmwm", "a1", "pref5")
T4 = 2.7764451051977987  # t_{0.975, 4}
ARMS = ("C0", "TW", "M1o", "M2o", "M1c", "M2c", "C0c", "PRIV")
REFS = ("nocomm", "REFC", "BEST")
CAUSAL = ("M1o", "M2o", "M1c", "M2c", "C0c")


def ci(d):
    d = np.asarray(d, float)
    m = d.mean()
    h = T4 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
    return [float(m), float(m - h), float(m + h)]


def sign_of(c):
    return "win" if c[1] > 0 else "loss" if c[2] < 0 else "tie"


def asym_class(key):
    hx = float(key.split("_")[0][2:])
    hy = float(key.split("_")[1][2:])
    r = hx / hy
    return "mirror" if r < 1 else "symmetric" if r == 1 else "moderate" if r <= 2 else "strong"


def load(stage="main"):
    rows = defaultdict(dict)
    with open(os.path.join(RES, f"plan_{stage}.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            rows[(r["point"], r["arm"], r["stream"], r["M"])][r["block"]] = r
    return rows


def zero_d():
    d = json.load(open(os.path.join(ROOT, "runs", "swarmwm", "a1", "pref", "step0d.json")))
    tuned = json.load(open(os.path.join(ROOT, "runs", "swarmwm", "a1", "pref", "step0d_pilot.json")))["tuned"]
    out = {}
    for g in d["grid"]:
        key = f"hx{g['hx']}_hy{g['hy']}_K{g['K']}_{g['regime']}_eps{g['eps']:g}"
        best = tuned[key]["_best_classical"] if key in tuned else None
        jb = g["J_blocks"]
        c = ci(np.array(jb["ROLL1"]) - np.array(jb[best])) if best in jb else None
        out[key] = dict(roll1_blocks=jb["ROLL1"], best=best, sign=sign_of(c) if c else None, roll1_vs_best=c)
    return out


def analyse(stage="main", stream=31, M=256, nb=5):
    rows = load(stage)
    zd = zero_d()
    points = sorted({k[0] for k in rows})
    res, checks = {}, []
    for pt in points:
        blocks = {}
        for a in ARMS + REFS:
            r = rows.get((pt, a, stream, M), {})
            if len(r) == nb:
                blocks[a] = [r[b] for b in range(nb)]
        if not all(a in blocks for a in ("C0", "nocomm", "REFC", "BEST")):
            continue
        J = {a: np.array([x["J"] for x in v]) for a, v in blocks.items()}
        dV = J["REFC"] - J["nocomm"]
        out = dict(group=dict(asym=asym_class(pt), sign0d=zd.get(pt, {}).get("sign")),
                   best_classical=blocks["BEST"][0]["best_classical"],
                   J={a: float(v.mean()) for a, v in J.items()}, dV=float(dV.mean()), contrasts={}, pct_dV={},
                   alloc={a: dict(sends=float(np.mean([x["sends"] for x in v])),
                                  sends_k=np.mean([x["sends_k"] for x in v], 0).tolist(),
                                  left_t=np.mean([x["left_t"] for x in v], 0).tolist(),
                                  ms_per_decision=float(np.mean([x["roll_ms"] for x in v])))
                          for a, v in blocks.items()})
        for a in J:
            if a in ("C0", "nocomm", "REFC", "BEST"):
                continue
            for ref in ("C0", "BEST"):
                if a == ref:
                    continue
                out["contrasts"][f"{a}-{ref}"] = ci(J[a] - J[ref])
                out["pct_dV"][f"{a}-{ref}"] = ci(100 * (J[a] - J[ref]) / dV)
            if "PRIV" in J and a != "PRIV":
                out["contrasts"][f"PRIV-{a}"] = ci(J["PRIV"] - J[a])
        out["contrasts"]["C0-BEST"] = ci(J["C0"] - J["BEST"])
        out["pct_dV"]["C0-BEST"] = ci(100 * (J["C0"] - J["BEST"]) / dV)
        if "PRIV" in J:
            den = ci(J["PRIV"] - J["C0"])
            out["contrasts"]["PRIV-C0"] = den
            if den[1] > 0:
                out["gap_recovery"] = {a: float((J[a].mean() - J["C0"].mean()) / (J["PRIV"].mean() - J["C0"].mean()))
                                       for a in J if a in CAUSAL + ("TW",)}
        if pt in zd:
            ref = np.array(zd[pt]["roll1_blocks"])
            checks.append(dict(point=pt, C0_mean_18M=float(J["C0"].mean()), roll1_mean_0d_11M=float(ref.mean()),
                               diff=float(J["C0"].mean() - ref.mean())))
        res[pt] = out
    return res, checks


def summarise(res):
    """Counts of contrast signs per 0d group, for each causal arm vs C0 and vs BEST."""
    summ = defaultdict(lambda: defaultdict(lambda: dict(win=0, tie=0, loss=0)))
    for pt, o in res.items():
        g = f"{o['group']['asym']}|0d-{o['group']['sign0d']}"
        for c, v in o["contrasts"].items():
            summ[c][g][sign_of(v)] += 1
            summ[c]["all"][sign_of(v)] += 1
    return {c: dict(v) for c, v in summ.items()}


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "main"
    if stage == "privdec":
        r = privdec()
        json.dump(r, open(os.path.join(RES, "plan_privdec_analysis.json"), "w"), indent=1)
        print(json.dumps(r["summary"], indent=1), r["n_points"])
        return
    res, checks = analyse(stage)
    summ = summarise(res)
    out = dict(design="2026-12-15_cisdm/pref-transition-prereg.md s5-s7", stage=stage, n_points=len(res),
               C0_vs_0d_means_different_seeds=checks, summary=summ, points=res)
    json.dump(out, open(os.path.join(RES, f"plan_analysis_{stage}.json"), "w"), indent=1)
    print(f"points complete: {len(res)}")
    if checks:
        dd = np.array([c["diff"] for c in checks])
        print(f"C0 (18M) - 0d ROLL1 (11M) point means: mean {dd.mean():+.4f}, max |.| {np.abs(dd).max():.4f}")
    for pt, o in res.items():
        cs = " ".join(f"{k}={v[0]:+.4f}[{v[1]:+.4f},{v[2]:+.4f}]" for k, v in o["contrasts"].items()
                      if k.endswith("-C0") or k == "C0-BEST")
        print(f"{pt:30s} {o['group']['asym']:9s} 0d:{o['group']['sign0d']}  {cs}")
    for c in sorted(summ):
        print(c, json.dumps(summ[c]["all"]))




# ----------------------------------------------------------------------------- privileged decomposition (16/12)
SUBSETS = ("F", "v", "w", "Fv", "Fw", "vw", "Fvw")


def privdec(nb=5):
    """value of exact current access to subsets of {F, v, w}: v(S) = J(P_S) - J(C0), paired by block (C0 from the main
    stage, same seeds and rollout stream). Shapley share of each component, main effects and the 3-way interaction,
    each with a t95 interval over blocks; summary by 0d group. Also: P_w - TW and P_Fvw - PRIV (old partial-mask
    fallback vs full mask; expected ~0)."""
    main_rows, pd_rows = load("main"), load("privdec")
    zd = zero_d()
    from itertools import combinations
    from math import factorial
    out = {}
    for pt in sorted({k[0] for k in pd_rows}):
        try:
            J0 = np.array([main_rows[(pt, "C0", 31, 256)][b]["J"] for b in range(nb)])
            V = {"": np.zeros(nb)}
            for c in SUBSETS:
                V[c] = np.array([pd_rows[(pt, f"P_{c}", 31, 256)][b]["J"] for b in range(nb)]) - J0
        except KeyError:
            continue
        key = lambda S: "".join(x for x in "Fvw" if x in S)
        shap = {}
        for i in "Fvw":
            rest = [x for x in "Fvw" if x != i]
            phi = np.zeros(nb)
            for r in range(3):
                for S in combinations(rest, r):
                    wgt = factorial(r) * factorial(3 - r - 1) / factorial(3)
                    phi += wgt * (V[key(S + (i,))] - V[key(S)])
            shap[i] = ci(phi)
        inter3 = V["Fvw"] - V["Fv"] - V["Fw"] - V["vw"] + V["F"] + V["v"] + V["w"]
        o = dict(group=dict(asym=asym_class(pt), sign0d=zd.get(pt, {}).get("sign")),
                 value={c: ci(V[c]) for c in SUBSETS}, shapley=shap, interaction_Fvw=ci(inter3),
                 interaction_pairs={p: ci(V[p] - V[p[0]] - V[p[1]]) for p in ("Fv", "Fw", "vw")})
        for new, old in (("P_w", "TW"), ("P_Fvw", "PRIV")):
            ob = main_rows.get((pt, old, 31, 256), {})
            if len(ob) == nb:
                o[f"{new}-{old}"] = ci(np.array([pd_rows[(pt, new, 31, 256)][b]["J"] - ob[b]["J"] for b in range(nb)]))
        out[pt] = o
    summ = {}
    for i in "Fvw":
        sh = np.array([o["shapley"][i][0] for o in out.values()])
        tot = np.array([o["value"]["Fvw"][0] for o in out.values()])
        summ[i] = dict(mean_shapley=float(sh.mean()) if len(sh) else None,
                       median_share=float(np.median(sh / np.where(np.abs(tot) > 1e-9, tot, np.nan))) if len(sh) else None)
    return dict(design="16/12 external review: privileged current-state decomposition {F, v, w}", n_points=len(out),
                summary=summ, points=out)

if __name__ == "__main__":
    main()
