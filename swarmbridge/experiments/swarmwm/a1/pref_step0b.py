"""A1-2 PRef step 0b driver (pre-declared in a1-2-pref-design.md section 4d).

Pilot blocks (2 x 2000, seeds 3,000,000 + 10,000 b + e): tune every arm at every point (h, K, regime, eps); best
causal = max J over PER, EoC, EoC-R, RF, RFL (RF+B excluded). G0 point = argmax (REFK - best) / dV; G0-L point =
argmax (REFKL - best) / dV. Confirmatory blocks (5 x 2000, seeds 4,000,000 + 10,000 b + e), frozen parameters:
all arms at all points; gates: gap >= 0.2 dV and the 95% t interval over 5 block means of the paired gap excludes 0.
Writes runs/swarmwm/a1/pref/step0b.json.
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
import pref2 as P  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
OUT = os.path.join(ROOT, "runs", "swarmwm", "a1", "pref")
HS, KS, REGS, EPSS = [0.03, 0.06, 0.10], [2, 4, 6, 10], ["R5b4", "R3"], [0.0, 0.2]
EB = 2000
PILOT = [3_000_000 + 10_000 * b + np.arange(EB) for b in range(2)]
CONF = [4_000_000 + 10_000 * b + np.arange(EB) for b in range(5)]


def pilot_job(args):
    h, reg, eps = args
    data = P.make_data(np.concatenate(PILOT), h, reg, eps)
    out = {}
    for K in KS:
        res = {}
        for arm in P.ALL_ARMS:
            if arm in P.GRIDS:
                Js = [float(P.simulate(data, arm, p, K)["J"].mean()) for p in P.GRIDS[arm]]
                k = int(np.argmax(Js))
                res[arm] = dict(param=P.GRIDS[arm][k], J=Js[k])
            else:
                res[arm] = dict(param=None, J=float(P.simulate(data, arm, None, K)["J"].mean()))
        best = max(P.CAUSAL, key=lambda a: res[a]["J"])
        dv = res["REFC"]["J"] - res["nocomm"]["J"]
        out[(h, K, reg, eps)] = dict(arms=res, best=best, dV=dv,
                                     ratio_K=(res["REFK"]["J"] - res[best]["J"]) / dv,
                                     ratio_KL=(res["REFKL"]["J"] - res[best]["J"]) / dv)
    return out


def conf_job(args):
    h, reg, eps, tuned = args
    blocks = [P.make_data(s, h, reg, eps) for s in CONF]
    out = {}
    for K in KS:
        tp = tuned[(h, K, reg, eps)]
        per = {}
        for arm in P.ALL_ARMS:
            r = [P.simulate(d, arm, tp["arms"][arm]["param"], K) for d in blocks]
            per[arm] = dict(J_ep=np.concatenate([x["J"] for x in r]),
                            sends=float(np.mean([x["sends"].mean() for x in r])),
                            stale=float(np.mean([x["stale"].mean() for x in r])),
                            receipts=float(np.mean([x["receipts"].mean() for x in r])))
        out[(h, K, reg, eps)] = per
    return out


def block_ci(diff):
    bm = diff.reshape(len(CONF), EB).mean(1)
    m, se = bm.mean(), bm.std(ddof=1) / np.sqrt(len(bm))
    q = stats.t.ppf(0.975, len(bm) - 1)
    return float(m), [float(m - q * se), float(m + q * se)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    combos = list(itertools.product(HS, REGS, EPSS))
    with Pool(args.procs) as pool:
        tuned = {}
        for r in pool.imap_unordered(pilot_job, combos):
            tuned.update(r)
            print(f"pilot {len(tuned)}/{len(combos) * len(KS)} {time.time() - t0:.0f}s", flush=True)
    op_K = max(tuned, key=lambda k: tuned[k]["ratio_K"])
    op_KL = max(tuned, key=lambda k: tuned[k]["ratio_KL"])
    with Pool(args.procs) as pool:
        conf = {}
        for r in pool.imap_unordered(conf_job, [(h, reg, eps, tuned) for h, reg, eps in combos]):
            conf.update(r)
            print(f"conf {len(conf)}/{len(combos) * len(KS)} {time.time() - t0:.0f}s", flush=True)

    def summ(key):
        tp, cf = tuned[key], conf[key]
        best = tp["best"]
        J = {a: float(cf[a]["J_ep"].mean()) for a in P.ALL_ARMS}
        f = lambda a, b: block_ci(cf[a]["J_ep"] - cf[b]["J_ep"])  # noqa: E731
        dv, dv_ci = f("REFC", "nocomm")
        gK, gK_ci = f("REFK", best)
        gKL, gKL_ci = f("REFKL", best)
        kl, kl_ci = f("REFKL", "REFK")
        rfl, rfl_ci = f("RFL", "RF")
        rfb, rfb_ci = f("RFB", best)
        return dict(h=key[0], K=key[1], regime=key[2], eps=key[3], best=best,
                    params={a: tp["arms"][a]["param"] for a in P.ALL_ARMS},
                    pilot_ratio_K=tp["ratio_K"], pilot_ratio_KL=tp["ratio_KL"], J=J,
                    sends={a: cf[a]["sends"] for a in P.ALL_ARMS}, stale={a: cf[a]["stale"] for a in P.ALL_ARMS},
                    receipts={a: cf[a]["receipts"] for a in P.ALL_ARMS},
                    dV=dv, dV_ci=dv_ci, gapK=gK, gapK_ci=gK_ci, gapK_frac=gK / dv,
                    gapKL=gKL, gapKL_ci=gKL_ci, gapKL_frac=gKL / dv, KL_minus_K=kl, KL_minus_K_ci=kl_ci,
                    RFL_minus_RF=rfl, RFL_minus_RF_ci=rfl_ci, RFB_minus_best=rfb, RFB_minus_best_ci=rfb_ci)

    rows = [summ(k) for k in sorted(conf)]
    sK, sKL = summ(op_K), summ(op_KL)
    passK = sK["gapK"] >= 0.2 * sK["dV"] and sK["gapK_ci"][0] > 0
    passKL = sKL["gapKL"] >= 0.2 * sKL["dV"] and sKL["gapKL_ci"][0] > 0
    res = dict(design="a1-2-pref-design.md section 4",
               G0=dict(point=list(op_K), passed=bool(passK), **sK),
               G0L=dict(point=list(op_KL), passed=bool(passKL), **sKL),
               grid=rows, wall_s=time.time() - t0)
    json.dump(res, open(os.path.join(OUT, "step0b.json"), "w"), indent=1)
    print(f"G0  point {op_K}: gap {sK['gapK']:+.4f} {sK['gapK_ci']} dV {sK['dV']:.4f} frac {sK['gapK_frac']:.3f} "
          f"-> {'PASS' if passK else 'FAIL'}")
    print(f"G0L point {op_KL}: gap {sKL['gapKL']:+.4f} {sKL['gapKL_ci']} dV {sKL['dV']:.4f} "
          f"frac {sKL['gapKL_frac']:.3f} -> {'PASS' if passKL else 'FAIL'}")
    for r in rows:
        print(f"h={r['h']:.2f} K={r['K']:2d} {r['regime']:5s} eps={r['eps']:.1f} dV={r['dV']:.3f} best={r['best']:5s} "
              f"K-gap={r['gapK_frac']:+.3f} KL-gap={r['gapKL_frac']:+.3f} KL-K={r['KL_minus_K']:+.4f} "
              f"RFL-RF={r['RFL_minus_RF']:+.4f} RFB-best={r['RFB_minus_best']:+.4f} rcpt={r['receipts']['RF']:.2f} | " +
              " ".join(f"{a}={r['J'][a]:.3f}" for a in P.ALL_ARMS))


if __name__ == "__main__":
    main()
