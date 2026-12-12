"""A1-2 PRef step 0 driver (pre-declared in a1-2-pref-design.md section 2e).

1. Pilot blocks (2 x 2000 episodes, seeds 1,000,000 + 10,000 b + e): tune every arm's parameter at every operating
   point (h, K, regime); best causal = max J over PER, EoC, EoC-R, RF; operating point = argmax of
   (J_REFK - J_best_causal) / (J_REFC - J_nocomm).
2. Confirmatory blocks (5 x 2000 episodes, seeds 2,000,000 + 10,000 b + e), parameters frozen: all arms at all
   points (descriptive) and gate G0 at the selected point: gap = J_REFK - J_best_causal (paired per episode), 95% t
   interval over the 5 block means; PASS iff gap >= 0.2 dV and the interval excludes 0.
Writes runs/swarmwm/a1/pref/step0.json and prints a summary.

  .venv\\Scripts\\python.exe swarmbridge\\experiments\\swarmwm\\a1\\pref_step0.py [--procs 4]
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pref as P  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
OUT = os.path.join(ROOT, "runs", "swarmwm", "a1", "pref")
HS, KS, REGS = [0.03, 0.06, 0.10], [1, 2, 3, 4, 6], ["R5b4", "R3"]
EB = 2000
PILOT = [1_000_000 + 10_000 * b + np.arange(EB) for b in range(2)]
CONF = [2_000_000 + 10_000 * b + np.arange(EB) for b in range(5)]


def tune(data, K):
    res = {}
    for arm in P.ALL_ARMS:
        if arm in P.GRIDS:
            Js = [float(P.simulate(data, arm, p, K)["J"].mean()) for p in P.GRIDS[arm]]
            k = int(np.argmax(Js))
            res[arm] = dict(param=P.GRIDS[arm][k], J=Js[k], grid=Js)
        else:
            res[arm] = dict(param=None, J=float(P.simulate(data, arm, None, K)["J"].mean()))
    best = max(P.CAUSAL, key=lambda a: res[a]["J"])
    dv = res["REFC"]["J"] - res["nocomm"]["J"]
    return dict(arms=res, best_causal=best, dV=dv, gap=res["REFK"]["J"] - res[best]["J"],
                ratio=(res["REFK"]["J"] - res[best]["J"]) / dv)


def pilot_job(args):
    h, reg = args
    data = P.make_data(np.concatenate(PILOT), h, reg)
    return {(h, K, reg): tune(data, K) for K in KS}


def conf_job(args):
    h, reg, tuned = args
    blocks = [P.make_data(s, h, reg) for s in CONF]
    out = {}
    for K in KS:
        tp = tuned[(h, K, reg)]
        per = {}
        for arm in P.ALL_ARMS:
            prm = tp["arms"][arm]["param"]
            r = [P.simulate(d, arm, prm, K) for d in blocks]
            per[arm] = dict(J_ep=np.concatenate([x["J"] for x in r]),
                            sends=float(np.mean([x["sends"].mean() for x in r])),
                            stale=float(np.mean([x["stale"].mean() for x in r])))
        out[(h, K, reg)] = per
    return out


def block_ci(diff_ep):
    bm = diff_ep.reshape(len(CONF), EB).mean(1)
    m = bm.mean()
    se = bm.std(ddof=1) / np.sqrt(len(bm))
    q = stats.t.ppf(0.975, len(bm) - 1)
    return float(m), [float(m - q * se), float(m + q * se)], [float(x) for x in bm]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    combos = list(itertools.product(HS, REGS))
    with Pool(args.procs) as pool:
        tuned = {}
        for r in pool.map(pilot_job, combos):
            tuned.update(r)
    print(f"pilot done {time.time() - t0:.0f}s", flush=True)
    op = max(tuned, key=lambda k: tuned[k]["ratio"])
    with Pool(args.procs) as pool:
        conf = {}
        for r in pool.map(conf_job, [(h, reg, tuned) for h, reg in combos]):
            conf.update(r)
    print(f"confirmatory done {time.time() - t0:.0f}s", flush=True)

    def summarise(key):
        tp, cf = tuned[key], conf[key]
        best = tp["best_causal"]
        J = {a: float(cf[a]["J_ep"].mean()) for a in P.ALL_ARMS}
        dv, dv_ci, _ = block_ci(cf["REFC"]["J_ep"] - cf["nocomm"]["J_ep"])
        gap, gap_ci, gap_blocks = block_ci(cf["REFK"]["J_ep"] - cf[best]["J_ep"])
        rfb, rfb_ci, _ = block_ci(cf["RFB"]["J_ep"] - cf[best]["J_ep"])
        kl, kl_ci, _ = block_ci(cf["REFKL"]["J_ep"] - cf["REFK"]["J_ep"])
        return dict(h=key[0], K=key[1], regime=key[2], best_causal=best,
                    params={a: tp["arms"][a]["param"] for a in P.ALL_ARMS},
                    pilot_ratio=tp["ratio"], J=J,
                    sends={a: cf[a]["sends"] for a in P.ALL_ARMS}, stale={a: cf[a]["stale"] for a in P.ALL_ARMS},
                    dV=dv, dV_ci=dv_ci, gap=gap, gap_ci=gap_ci, gap_blocks=gap_blocks, gap_frac=gap / dv,
                    RFB_minus_best=rfb, RFB_minus_best_ci=rfb_ci, RFB_frac_of_gap=(rfb / gap if gap else None),
                    REFKL_minus_REFK=kl, REFKL_minus_REFK_ci=kl_ci)

    rows = [summarise(k) for k in sorted(conf)]
    sel = summarise(op)
    passed = sel["gap"] >= 0.2 * sel["dV"] and sel["gap_ci"][0] > 0
    res = dict(design="a1-2-pref-design.md section 2", operating_point=dict(h=op[0], K=op[1], regime=op[2]),
               gate=dict(rule="gap >= 0.2 dV and 95% t CI over 5 blocks excludes 0", passed=bool(passed), **sel),
               grid=rows, pilot={f"{k[0]}_{k[1]}_{k[2]}": dict(ratio=v["ratio"], best=v["best_causal"],
                                                                 J={a: v["arms"][a]["J"] for a in P.ALL_ARMS})
                                 for k, v in tuned.items()},
               wall_s=time.time() - t0)
    json.dump(res, open(os.path.join(OUT, "step0.json"), "w"), indent=1)
    print(f"operating point (pilot): h={op[0]} K={op[1]} {op[2]}  pilot ratio {tuned[op]['ratio']:.3f}")
    print(f"G0: gap {sel['gap']:.4f} {sel['gap_ci']} dV {sel['dV']:.4f} frac {sel['gap_frac']:.3f} -> "
          f"{'PASS' if passed else 'FAIL'}")
    for r in rows:
        print(f"h={r['h']:.2f} K={r['K']} {r['regime']:5s} dV={r['dV']:.3f} best={r['best_causal']:5s} "
              f"gap={r['gap']:+.4f} [{r['gap_ci'][0]:+.4f},{r['gap_ci'][1]:+.4f}] frac={r['gap_frac']:+.3f} "
              f"RFB-best={r['RFB_minus_best']:+.4f} KL-K={r['REFKL_minus_REFK']:+.4f} | " +
              " ".join(f"{a}={r['J'][a]:.3f}" for a in P.ALL_ARMS))


if __name__ == "__main__":
    main()
