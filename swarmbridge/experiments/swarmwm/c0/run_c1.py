"""Exp C1 runner: learnable prediction headroom (only the planner's target prediction varies).

    .venv\\Scripts\\python.exe swarmbridge\\experiments\\swarmwm\\c0\\run_c1.py --episodes 30 --procs 6

Arms (all = the C0 communication-aware flight MPC `joint` with greedy communication):
  C1-0 cv            reused from runs/swarmwm/c0/c0_episodes.csv (bit-identity checked: --check)
  C1-1 ou_mean       known OU conditional mean + border mirroring / obstacle push-out
  C1-2 ou_samples    OU rollouts, M = 8, clipped to the area
  C1-3 ou_reflect    OU rollouts through sim.target_step (border + obstacle reflection)
  C1-4 mlp           learned predictor (runs/swarmwm/c1/c1_mlp.npz, trained on seeds 5000+)
  C1-5 priv_observed PRIVILEGED future of targets observed at least once; others = C1-1
  C1-6 priv_best     PRIVILEGED best-found reference from C0 (same code path and seeds)

Pre-registered decision rule (also in reports/.../c1-prediction-headroom.md, written before the run):
  G5 = mean(C1-5 - C1-0). If max over C1-1..C1-3 of mean(arm - C1-0) >= 0.7 * G5, a neural
  predictor is not justified in C0 for that regime. If < 70% and C1-4 beats the best of
  C1-1..C1-3 with a paired CI excluding 0, a learned predictor is justified there.
  Regimes where the CI of G5 includes 0: "no learnable prediction headroom".
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from sim import run_episode  # noqa: E402
from policies import Planner  # noqa: E402
from predictors import (CVPredictor, OUMeanPredictor, OUSamplePredictor, PrivObservedPredictor,  # noqa: E402
                        MLPPredictor)
from run_c0 import REGIMES, METRICS, boot_ci  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
OUT = os.path.join(ROOT, "runs", "swarmwm", "c1")
C0_CSV = os.path.join(ROOT, "runs", "swarmwm", "c0", "c0_episodes.csv")
MLP_PATH = os.path.join(OUT, "c1_mlp.npz")
C1_REGIMES = ["M-bscenter", "M-base", "U5", "H-link", "H-dense", "H-fleet3", "NC-perfect-link"]
ARMS = {"C1-1": "ou_mean", "C1-2": "ou_samples", "C1-3": "ou_reflect", "C1-4": "mlp", "C1-5": "priv_observed"}
LABEL = {"C1-0": "CV (C0 planner)", "C1-1": "OU mean", "C1-2": "OU samples (M=8)", "C1-3": "OU + reflection samples",
         "C1-4": "learned MLP", "C1-5": "PRIV: future of observed targets", "C1-6": "PRIV: C0 best-found"}


def make_pred(name):
    return {"cv": CVPredictor, "ou_mean": OUMeanPredictor,
            "ou_samples": lambda: OUSamplePredictor(8, False), "ou_reflect": lambda: OUSamplePredictor(8, True),
            "priv_observed": PrivObservedPredictor, "mlp": lambda: MLPPredictor(MLP_PATH)}[name]()


def task(args):
    regime, seed, arm = args
    t0 = time.time()
    res, _ = run_episode(REGIMES[regime], seed, Planner("joint", pred=make_pred(ARMS[arm])))
    res.update(regime=regime, seed=seed, arm=arm, wall_s=time.time() - t0)
    return res


def load_c0():
    """C1-0 = C0 'joint', C1-6 = C0 priv_best (best realised reward over the six C0 controllers)."""
    rows = list(csv.DictReader(open(C0_CSV)))
    tab = {}
    for r in rows:
        tab.setdefault((r["regime"], int(r["seed"])), {})[r["policy"]] = {m: float(r[m]) for m in METRICS}
    return tab


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def analyse(rows, c0, regimes, seeds):
    out = {}
    for rg in regimes:
        present = [a for a in ARMS if any(r["arm"] == a for r in rows)]
        T = {a: {} for a in ["C1-0", "C1-6"] + present}
        for s in seeds:
            pols = c0[(rg, s)]
            T["C1-0"][s] = pols["joint"]
            best = max(pols, key=lambda k: pols[k]["reward"])
            T["C1-6"][s] = dict(pols[best], picked=best)
        for r in rows:
            if r["regime"] == rg:
                T[r["arm"]][r["seed"]] = r
        ss = [s for s in seeds if all(s in T[a] for a in T)]
        summ = {"n": len(ss), "arms": {}, "vs_c10": {}}
        for a in T:
            summ["arms"][a] = {m: float(np.mean([T[a][s][m] for s in ss])) for m in METRICS}
        g6 = np.mean([T["C1-6"][s]["reward"] - T["C1-0"][s]["reward"] for s in ss])
        g5 = np.mean([T["C1-5"][s]["reward"] - T["C1-0"][s]["reward"] for s in ss]) if "C1-5" in T else np.nan
        for a in T:
            if a == "C1-0":
                continue
            d = [T[a][s]["reward"] - T["C1-0"][s]["reward"] for s in ss]
            mean, lo, hi = boot_ci(d)
            dc = [T[a][s]["c_track"] - T["C1-0"][s]["c_track"] for s in ss]
            mc, lc, hc = boot_ci(dc)
            summ["vs_c10"][a] = {"mean": mean, "lo": lo, "hi": hi, "c_track": [mc, lc, hc],
                                 "frac_priv_gap": float(mean / g6) if g6 > 0 else None,
                                 "frac_learnable_gap": float(mean / g5) if g5 > 0 else None,
                                 "beats_c16": int(sum(T[a][s]["reward"] > T["C1-6"][s]["reward"] for s in ss))}
        if not all(a in present for a in ARMS):
            summ["decision"] = {"verdict": f"incomplete: arms present {present}"}
            out[rg] = summ
            continue
        best_k = max(["C1-1", "C1-2", "C1-3"], key=lambda a: summ["vs_c10"][a]["mean"])
        d4 = [T["C1-4"][s]["reward"] - T[best_k][s]["reward"] for s in ss]
        m4, l4, h4 = boot_ci(d4)
        g5ci = summ["vs_c10"]["C1-5"]
        frac = summ["vs_c10"][best_k]["mean"] / g5 if g5 > 0 else None
        if g5ci["lo"] <= 0:
            verdict = "no learnable prediction headroom (CI of G5 includes 0)"
        elif frac is not None and frac >= 0.7:
            verdict = f"neural predictor NOT justified ({best_k} closes {frac:.0%} of G5)"
        elif l4 > 0:
            verdict = f"learned predictor justified (C1-4 beats {best_k}: {m4:+.3f} [{l4:+.3f}, {h4:+.3f}])"
        else:
            verdict = (f"known-model predictors close {frac:.0%} of G5 (< 70%) but C1-4 does not beat {best_k} "
                       f"({m4:+.3f} [{l4:+.3f}, {h4:+.3f}])")
        summ["decision"] = {"G5": float(g5), "G6": float(g6), "best_known": best_k,
                            "best_known_frac_G5": frac, "c14_minus_best_known": [m4, l4, h4], "verdict": verdict}
        out[rg] = summ
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--regimes", default=",".join(C1_REGIMES))
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--analyse-only", action="store_true",
                    help="skip running; analyse all c1_episodes_*.csv in --out")
    args = ap.parse_args()
    regimes = args.regimes.split(",")
    arms = args.arms.split(",")
    seeds = [args.seed0 + e for e in range(args.episodes)]
    os.makedirs(args.out, exist_ok=True)
    c0 = load_c0()
    # bit-identity check of the C1-0 reuse: rerun C0 'joint' through the predictor hook (CV)
    chk = []
    for rg, s in ((regimes[0], seeds[0]), (regimes[-1], seeds[-1])):
        r, _ = run_episode(REGIMES[rg], s, Planner("joint", pred=CVPredictor()))
        chk.append({"regime": rg, "seed": s, "c1_cv": r["reward"], "c0_joint": c0[(rg, s)]["joint"]["reward"]})
        assert abs(r["reward"] - c0[(rg, s)]["joint"]["reward"]) < 1e-12, chk[-1]
    print("C1-0 reuse check OK", chk, flush=True)
    if not args.analyse_only:
        run_arms(args, regimes, arms, seeds)
    rows = []
    for fn in sorted(os.listdir(args.out)):
        if fn.startswith("c1_episodes_") and fn.endswith(".csv"):
            for r in csv.DictReader(open(os.path.join(args.out, fn))):
                r = {k: (v if k in ("regime", "arm") else (int(v) if k == "seed" else float(v))) for k, v in r.items()}
                rows.append(r)
    wall = float(sum(r["wall_s"] for r in rows)) / max(1, args.procs)
    finish(args, rows, c0, regimes, seeds, chk, wall)


def run_arms(args, regimes, arms, seeds):
    cost = {"C1-2": 3, "C1-3": 3}
    tasks = [(rg, s, a) for rg in regimes for s in seeds for a in arms]
    tasks.sort(key=lambda t: -cost.get(t[2], 1))
    t0 = time.time()
    rows = []
    path = os.path.join(args.out, "c1_episodes_" + "_".join(a.replace("C1-", "") for a in arms) + ".csv")
    cols = ["regime", "arm", "seed"] + METRICS + ["wall_s"]
    with open(path, "w", newline="") as f, Pool(min(args.procs, 6)) as pool:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for k, r in enumerate(pool.imap_unordered(task, tasks, chunksize=1)):
            rows.append(r)
            w.writerow(r)
            f.flush()
            if (k + 1) % 50 == 0:
                print(f"{k + 1}/{len(tasks)} done, {time.time() - t0:.0f} s", flush=True)
    print(f"arms {arms}: wall {time.time() - t0:.0f} s", flush=True)


def finish(args, rows, c0, regimes, seeds, chk, wall):
    summary = analyse(rows, c0, regimes, seeds)
    manifest = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "episodes": args.episodes, "seeds": seeds,
                "regimes": regimes, "arms": ARMS, "wall_s_est": wall, "procs": args.procs,
                "cpu_s_total": float(sum(r["wall_s"] for r in rows)), "c10_reuse_check": chk,
                "code_sha256_16": {f: sha(os.path.join(HERE, f)) for f in
                                   ("sim.py", "policies.py", "predictors.py", "run_c1.py", "train_c1_mlp.py")},
                "mlp_sha256_16": sha(MLP_PATH) if os.path.exists(MLP_PATH) else None}
    with open(os.path.join(args.out, "c1_summary.json"), "w") as f:
        json.dump({"manifest": manifest, "regimes": summary}, f, indent=1)
    with open(os.path.join(args.out, "c1_contrasts.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["regime", "arm", "label", "mean_vs_c10", "lo", "hi", "frac_priv_gap", "frac_learnable_gap",
                    "ctrl_ms", "ctrl_ms_p95"])
        for rg in regimes:
            S = summary[rg]
            for a, c in S["vs_c10"].items():
                w.writerow([rg, a, LABEL[a], f"{c['mean']:.4f}", f"{c['lo']:.4f}", f"{c['hi']:.4f}",
                            "" if c["frac_priv_gap"] is None else f"{c['frac_priv_gap']:.3f}",
                            "" if c["frac_learnable_gap"] is None else f"{c['frac_learnable_gap']:.3f}",
                            f"{S['arms'][a]['ctrl_ms']:.1f}", f"{S['arms'][a]['ctrl_ms_p95']:.1f}"])
    for rg in regimes:
        S = summary[rg]
        print(rg, " ".join(f"{a}={c['mean']:+.3f}[{c['lo']:+.3f},{c['hi']:+.3f}]" for a, c in S["vs_c10"].items()))
        print("   ", S["decision"]["verdict"])


if __name__ == "__main__":
    main()
