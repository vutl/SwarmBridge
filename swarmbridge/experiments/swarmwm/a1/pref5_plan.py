"""A-D planning factorial (pre-registration 2026-12-15_cisdm/pref-transition-prereg.md section 5).

Same ROLL1 planner in every arm (0d base continuation per point, M = 256, proxy 'move', CRN rollout streams); arms
differ only in the w transition, the w given at the decision and the continuation belief:
  C0 (= 0d ROLL1), TW (true current w; privileged), M1o, M2o, M1c, M2c, C0c, PRIV (true current F, v, w; privileged).
References re-run on the same seeds: nocomm, REFC (for dV), the 0d pilot-best classical rule.
Seeds: 5 confirmatory blocks x 2,000 episodes, 18,000,000 + 10,000 b + e (shared across points, as 0d).
Stages: main (44 points) | mcvar (12 subset points: second rollout stream 32 and M = 512 for C0 and --arm) |
smoke (one point, tiny blocks, timing). Output runs/swarmwm/a1/pref5/plan_<stage>.jsonl, one line per (point, arm,
block); --resume skips finished lines.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pref4 as P4  # noqa: E402
import pref5 as P5  # noqa: E402
import pref5_fit as PF  # noqa: E402
import pref_step0d as D  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
RES = os.path.join(ROOT, "runs", "swarmwm", "a1", "pref5")
CONF_BASE, EB, NB = 18_000_000, 2000, 5
ARMS = {"C0": dict(), "TW": dict(wmode="true"), "M1o": dict(rho="M1"), "M2o": dict(rho="M2"),
        "M1c": dict(rho="M1", imag="obs"), "M2c": dict(rho="M2", imag="obs"), "C0c": dict(imag="obs"),
        "PRIV": dict(wmode="priv")}
# 16/12 privileged current-state decomposition (external review): same planner as C0 (open continuation), exact current
# access to each non-empty subset of {F, v, w}; P_w and P_Fvw re-run TW / PRIV with the full-shape mask
PRIV_ARMS = {f"P_{c}": dict(wmode=f"p{c}") for c in ("F", "v", "w", "Fv", "Fw", "vw", "Fvw")}
ARMS.update(PRIV_ARMS)
REFS = ("nocomm", "REFC", "BEST")
_MODELS = {}


def models():
    if not _MODELS:
        m1, m2 = PF.load_models()
        _MODELS.update(M1=m1, M2=m2)
    return _MODELS


def run_block(args):
    pt, name, b, eb, sbase, stream, M = args
    tuned = json.load(open(os.path.join(ROOT, "runs", "swarmwm", "a1", "pref", "step0d_pilot.json")))["tuned"]
    tp = tuned[D.pkey(pt)]
    hz, K, reg, eps = pt
    data = P4.make_data(sbase + 10_000 * b + np.arange(eb), hz[0], hz[1], reg, eps)
    timing = {}
    t0 = time.time()
    P4.ROLL_STREAM = stream
    if name in REFS:
        arm = tp["_best_classical"] if name == "BEST" else name
        prm = tp[arm]["param"] if name == "BEST" else None
        if isinstance(prm, list):
            prm = tuple(prm)
        o = P5.run_chunked5(data, D.SIM_ARM.get(arm, arm), prm, K, chunk=1000, record=True, timing=timing)
    else:
        cfg = ARMS[name]
        prm = D.roll_param("ROLL1", tp) | dict(M=M)
        rho = models()[cfg["rho"]] if "rho" in cfg else None
        o = P5.run_chunked5(data, "ROLL1", prm, K, chunk=1000, record=True, timing=timing, rho_model=rho,
                            wmode=cfg.get("wmode", "filter"), imag=cfg.get("imag", "open"))
    return dict(point=D.pkey(pt), arm=name, block=b, eb=eb, stream=stream, M=M, J=float(o["J"].mean()),
                J_sq=float((o["J"] ** 2).mean()), sends=float(o["sends"].mean()),
                sends_k=o["sends_k"].mean(0).tolist(), left_t=o["left_t"].mean(0).tolist(),
                roll_ms=1000 * timing.get("roll_s", 0.0) / max(timing.get("n_roll", 0), 1),
                n_roll=int(timing.get("n_roll", 0)), wall_s=time.time() - t0,
                best_classical=tp["_best_classical"] if name == "BEST" else None)


def jobs_for(stage, arm_extra=None):
    if stage == "smoke":
        pt = ((0.24, 0.06), 4, "R5b4", 0.0)
        return [(pt, n, b, 40, 12_970_000, 31, 256) for n in list(ARMS) + list(REFS) for b in range(2)]
    if stage == "main":
        js = []
        for pt in D.points():
            for n in list(REFS) + [a for a in ARMS if a not in PRIV_ARMS]:
                js += [(pt, n, b, EB, CONF_BASE, 31, 256) for b in range(NB)]
        return js
    if stage == "privdec":
        return [(pt, n, b, EB, CONF_BASE, 31, 256) for pt in D.points() for n in PRIV_ARMS for b in range(NB)]
    if stage == "mcvar":
        sub = [p for p in D.points() if p[2] == "R5b4" and p[3] == 0.0 and p[0] in D.SUB_HZ]
        js = []
        for pt in sub:
            for n in ["C0"] + ([arm_extra] if arm_extra else []):
                js += [(pt, n, b, EB, CONF_BASE, 32, 256) for b in range(NB)]
                js += [(pt, n, b, EB, CONF_BASE, 31, 512) for b in range(NB)]
        return js
    raise ValueError(stage)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["smoke", "main", "mcvar", "privdec"], default="smoke")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--arm", default=None, help="extra arm for mcvar")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    out = os.path.join(RES, f"plan_{a.stage}.jsonl")
    js = jobs_for(a.stage, a.arm)
    done = set()
    if a.resume and os.path.exists(out):
        for line in open(out):
            r = json.loads(line)
            done.add((r["point"], r["arm"], r["block"], r["stream"], r["M"]))
    js = [j for j in js if (D.pkey(j[0]), j[1], j[2], j[5], j[6]) not in done]
    # expensive arms first so the pool drains evenly
    cost = {"M2c": 6, "M1c": 5, "C0c": 4, "M2o": 3, "M1o": 2}
    js.sort(key=lambda j: -cost.get(j[1], 1))
    t0 = time.time()
    with Pool(a.procs) as pool, open(out, "a") as fo:
        for i, r in enumerate(pool.imap_unordered(run_block, js)):
            fo.write(json.dumps(r) + "\n")
            fo.flush()
            print(f"{i + 1}/{len(js)} {r['point']} {r['arm']} b{r['block']} J={r['J']:.4f} "
                  f"roll_ms={r['roll_ms']:.2f} {r['wall_s']:.0f}s total {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
