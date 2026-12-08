"""Exp C0 runner: embodied headroom (joint flight+comm planning vs decoupled) over regimes.

Usage (Windows venv, CPU):
    .venv\\Scripts\\python.exe swarmbridge\\experiments\\swarmwm\\c0\\run_c0.py --episodes 30 --procs 6

Pre-registered decision rule (fixed before the first full run, 08/12):
  G-C1 passes in a regime iff, for d = reward(joint) - reward(patrol) per episode (paired seeds),
    (i) the 95% bootstrap CI of mean(d) excludes 0 (lower bound > 0), and
    (ii) mean(d) >= 0.02 (2 points of normalised capped tracking error, ~2 m at e_cap = 100 m), and
    (iii) the joint policy reduces patrol's mean tracking cost by >= 10% (relative).
  The same rule applied to joint - percep (link/receiver-blind active sensing) is reported as
  G-C1-strict: it isolates the value of communication-aware flight.
  priv / priv_best are PRIVILEGED best-found references, not bounds.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from sim import Params, run_episode  # noqa: E402
from policies import make  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
OUT = os.path.join(ROOT, "runs", "swarmwm", "c0")

POLICIES = ["hover", "random", "patrol", "percep", "joint", "priv"]
BASE = Params()

REGIMES = {
    # negative controls -------------------------------------------------------------
    "NC-omni": replace(BASE, name="NC-omni", fov=1e4, pd_max=1.0, pd_alpha=0.0, sig1=0.0, n_obs=0,
                       link_perfect=True, k_msg=12),
    "NC-perfect-link": replace(BASE, name="NC-perfect-link", link_perfect=True, k_msg=12),
    "NC-static": replace(BASE, name="NC-static", tgt_speed=0.0),
    "NC-sense-free": replace(BASE, name="NC-sense-free", fov=2000.0, pd_alpha=0.0, sig1=0.0, n_obs=0),
    # ladder ---------------------------------------------------------------------------
    "E-easy": replace(BASE, name="E-easy", n_tgt=6, tgt_speed=2.0, fov=250.0, n_obs=4, link_d50=900.0,
                      k_msg=3),
    "M-bscenter": replace(BASE, name="M-bscenter", bs_x=500.0, bs_y=500.0, link_d50=400.0),
    "M-base": replace(BASE, name="M-base"),
    "U5": replace(BASE, name="U5", n_uav=5, n_tgt=15, n_obs=10),
    "H-link": replace(BASE, name="H-link", link_d50=400.0, link_w=60.0),
    "H-dense": replace(BASE, name="H-dense", n_tgt=20, tgt_speed=8.0, fov=120.0, n_obs=12),
    "H-fleet3": replace(BASE, name="H-fleet3", n_uav=3, n_tgt=20, tgt_speed=8.0, fov=120.0, n_obs=12,
                        link_d50=450.0),
}

CONTRASTS = [  # (label, a, b): mean(a - b)
    ("joint-patrol", "joint", "patrol"),
    ("joint-percep", "joint", "percep"),
    ("percep-patrol", "percep", "patrol"),
    ("joint-hover", "joint", "hover"),
    ("joint-random", "joint", "random"),
    ("priv-joint", "priv", "joint"),
    ("privbest-joint", "priv_best", "joint"),
    ("priv-patrol", "priv", "patrol"),
    ("privbest-patrol", "priv_best", "patrol"),
]
METRICS = ["reward", "c_track", "miss", "err_mean", "energy", "msgs", "deliv", "ctrl_ms", "ctrl_ms_p95"]


def task(args):
    regime, seed, pol = args
    t0 = time.time()
    res, _ = run_episode(REGIMES[regime], seed, make(pol))
    res.update(regime=regime, seed=seed, policy=pol, wall_s=time.time() - t0)
    return res


def boot_ci(d, n=10000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def analyse(rows, regimes):
    out = {}
    for rg in regimes:
        R = [r for r in rows if r["regime"] == rg]
        seeds = sorted({r["seed"] for r in R})
        tab = {pol: {r["seed"]: r for r in R if r["policy"] == pol} for pol in POLICIES}
        seeds = [s for s in seeds if all(s in tab[pol] for pol in POLICIES)]
        # PRIVILEGED best-found: per episode, the best realised reward over all candidates
        tab["priv_best"] = {}
        for s in seeds:
            best = max(POLICIES, key=lambda pol: tab[pol][s]["reward"])
            row = dict(tab[best][s])
            row["policy"] = "priv_best"
            row["picked"] = best
            tab["priv_best"][s] = row
        summ = {"n": len(seeds), "params": REGIMES[rg].to_dict(), "policies": {}, "contrasts": {}}
        for pol in POLICIES + ["priv_best"]:
            summ["policies"][pol] = {m: float(np.mean([tab[pol][s][m] for s in seeds])) for m in METRICS}
        summ["priv_best_picked"] = {pol: int(sum(tab["priv_best"][s]["picked"] == pol for s in seeds))
                                    for pol in POLICIES}
        for lab, a, b in CONTRASTS:
            c = {}
            for m in ("reward", "c_track", "miss"):
                d = [tab[a][s][m] - tab[b][s][m] for s in seeds]
                mean, lo, hi = boot_ci(d)
                c[m] = {"mean": mean, "lo": lo, "hi": hi}
            c["violations"] = int(sum(tab[a][s]["reward"] < tab[b][s]["reward"] for s in seeds))
            summ["contrasts"][lab] = c

        def gate(a, b):
            c = summ["contrasts"][f"{a}-{b}"]["reward"]
            ct_b = summ["policies"][b]["c_track"]
            ct_a = summ["policies"][a]["c_track"]
            rel = (ct_b - ct_a) / max(ct_b, 1e-9)
            ok = c["lo"] > 0 and c["mean"] >= 0.02 and rel >= 0.10
            return {"pass": bool(ok), "ci_excl_0": bool(c["lo"] > 0), "mean_ge_0.02": bool(c["mean"] >= 0.02),
                    "rel_ctrack_reduction": float(rel)}
        summ["G-C1"] = gate("joint", "patrol")
        summ["G-C1-strict"] = gate("joint", "percep")
        out[rg] = summ
    return out


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--regimes", default="all")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    regimes = list(REGIMES) if args.regimes == "all" else args.regimes.split(",")
    seeds = [args.seed0 + e for e in range(args.episodes)]
    os.makedirs(args.out, exist_ok=True)
    cost = {"joint": 3, "percep": 3, "priv": 2}
    tasks = [(rg, s, pol) for rg in regimes for s in seeds for pol in POLICIES]
    tasks.sort(key=lambda t: -cost.get(t[2], 0))
    t0 = time.time()
    rows = []
    with Pool(min(args.procs, 6)) as pool:
        for k, r in enumerate(pool.imap_unordered(task, tasks, chunksize=1)):
            rows.append(r)
            if (k + 1) % 100 == 0:
                print(f"{k + 1}/{len(tasks)} done, {time.time() - t0:.0f} s", flush=True)
    wall = time.time() - t0
    rows.sort(key=lambda r: (r["regime"], r["policy"], r["seed"]))
    cols = ["regime", "policy", "seed"] + METRICS + ["wall_s"]
    with open(os.path.join(args.out, "c0_episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    summary = analyse(rows, regimes)
    manifest = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "episodes": args.episodes, "seeds": seeds, "regimes": regimes, "policies": POLICIES,
        "wall_s": wall, "procs": args.procs,
        "code_sha256_16": {f: sha(os.path.join(HERE, f)) for f in ("sim.py", "policies.py", "run_c0.py")},
        "cpu_s_total": float(sum(r["wall_s"] for r in rows)),
    }
    with open(os.path.join(args.out, "c0_summary.json"), "w") as f:
        json.dump({"manifest": manifest, "regimes": summary}, f, indent=1)
    # compact table
    with open(os.path.join(args.out, "c0_contrasts.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["regime", "contrast", "metric", "mean", "lo", "hi", "violations"])
        for rg in regimes:
            for lab, c in summary[rg]["contrasts"].items():
                for m in ("reward", "c_track", "miss"):
                    w.writerow([rg, lab, m, f"{c[m]['mean']:.4f}", f"{c[m]['lo']:.4f}", f"{c[m]['hi']:.4f}",
                                c["violations"]])
    print(f"wall {wall:.0f} s")
    for rg in regimes:
        s = summary[rg]
        P = s["policies"]
        C = s["contrasts"]
        print(f"{rg:16s} n={s['n']} R: " + " ".join(f"{p}={P[p]['reward']:.3f}" for p in POLICIES + ["priv_best"]))
        for lab in ("joint-patrol", "joint-percep", "priv-joint", "privbest-joint"):
            c = C[lab]["reward"]
            print(f"   {lab:15s} {c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] viol={C[lab]['violations']}")
        print(f"   G-C1 {s['G-C1']}  strict {s['G-C1-strict']}")


if __name__ == "__main__":
    main()
