"""A1-2 PRef step 0d driver: finite-budget planning in full PRef with asymmetric fact hazards (pre-declared in
a1-2-pref-design.md section 8). Simulator: pref4.py.

Points: hazards (h_x, h_y) in HZ x K {2, 4, 6} x regime {R5b4, R3}, eps 0 (42 points), plus the eps 0.2 subset.
Pilot 2 x 2000 episodes (seeds 9,000,000 + 10,000 b + e) for tuning; confirmatory 5 x 2000 (11,000,000 + 10,000 b
+ e). Paired per-episode differences; 95% t interval over the 5 confirmatory block means (df 4). Every arm's
per-block means are stored, so any paired contrast's interval can be recomputed from the JSON.

Outputs (runs/swarmwm/a1/pref/): step0d_pilot.json, step0d_conf.jsonl (one line per finished confirmatory job;
--resume skips finished jobs), step0d.json (assembled summary), step0d.log.
Modes: --smoke (one point, 2 x 100 pilot / 5 x 40 confirmatory episodes, all arms, plus an M comparison) and
--timing (cost estimate of the full run).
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
import pref4 as P  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
OUT = os.path.join(ROOT, "runs", "swarmwm", "a1", "pref")
EB, NB, NPB = 2000, 5, 2
PILOT_BASE, CONF_BASE = 9_000_000, 11_000_000
SMOKE_PILOT_BASE, SMOKE_CONF_BASE, TIMING_BASE = 12_000_000, 12_500_000, 12_900_000   # never used for results
HZ = [(0.03, 0.03), (0.06, 0.06), (0.12, 0.03), (0.24, 0.06), (0.075, 0.075), (0.15, 0.15), (0.03, 0.12)]
KS, REGS = [2, 4, 6], ["R5b4", "R3"]
EPS_POINTS = [((0.24, 0.06), 4, "R5b4", 0.2), ((0.15, 0.15), 4, "R5b4", 0.2)]
SUB_HZ = [(0.12, 0.03), (0.24, 0.06), (0.075, 0.075), (0.15, 0.15)]   # ROLL2 / ROLL1-F subset (R5b4, eps 0)
M_ROLL = 256
CHUNK, CHUNK_ROLL = 1000, 1000
BASES = ("RFBJ", "MYO", "LT", "LTB")                   # rollout continuation candidates
CLASSICAL = ("EoCR", "RFJ", "RFBJ", "MYO", "LT", "LTB")
THR_ARMS = ("nocomm", "REFC", "EoCR", "RFJ", "RFBJ", "MYO", "LT", "LTB", "REFK", "REFKL")
SIM_ARM = {"RFJ": "RF", "RFBJ": "RFB"}                 # name -> pref4 arm (joint score throughout)


def points():
    pts = [(hz, K, reg, 0.0) for hz in HZ for K in KS for reg in REGS]
    return pts + list(EPS_POINTS)


def roll_arms(pt):
    hz, K, reg, eps = pt
    arms = ["ROLL1"]
    if reg == "R5b4" and eps == 0.0 and hz in SUB_HZ:
        arms += ["ROLL2", "ROLL1F"]
    return arms


def pkey(pt):
    hz, K, reg, eps = pt
    return f"hx{hz[0]:g}_hy{hz[1]:g}_K{K}_{reg}_eps{eps:g}"


def seeds_of(base, nb, eb):
    return [base + 10_000 * b + np.arange(eb) for b in range(nb)]


# ------------------------------------------------------------------ running arms
def run(data, name, prm, K, record=False, timing=None):
    if name in ("ROLL1", "ROLL2", "ROLL1F"):
        arm = "ROLL1" if name == "ROLL1F" else name
        return P.run_chunked(data, arm, prm, K, chunk=CHUNK_ROLL, record=record, timing=timing)
    arm = SIM_ARM.get(name, name)
    return P.run_chunked(data, arm, prm, K, chunk=CHUNK, record=record, timing=timing)


def tune_grid(data, name, grid, K):
    Js = [float(run(data, name, g, K)["J"].mean()) for g in grid]
    k = int(np.argmax(Js))
    return dict(param=grid[k], J=Js[k], curve=Js, grid=grid)


def pilot_job(args):
    pt, nb, eb = args[:3]
    sbase = args[3] if len(args) > 3 else PILOT_BASE
    hz, K, reg, eps = pt
    t0 = time.time()
    data = P.make_data(np.concatenate(seeds_of(sbase, nb, eb)), hz[0], hz[1], reg, eps)
    r = {}
    for n in ("nocomm", "REFC"):
        r[n] = dict(param=None, J=float(run(data, n, None, K)["J"].mean()))
    r["EoCR"] = tune_grid(data, "EoCR", P.EOCR_GRID, K)
    for n in ("RFJ", "RFBJ", "MYO", "REFK"):
        r[n] = tune_grid(data, n, P.THETAS, K)
    if reg == "R5b4":
        r["REFKL"] = tune_grid(data, "REFKL", P.THETAS, K)
    r["LT"] = tune_grid(data, "LT", [(th, H) for H in P.HS_LT for th in P.THETAS_LT], K)
    H_lt = r["LT"]["param"][1]
    r["LTB"] = tune_grid(data, "LTB", [(th, H_lt) for th in P.THETAS_LT], K)
    base = max(BASES, key=lambda n: r[n]["J"])
    r["_base"] = base
    r["_best_classical"] = max(CLASSICAL, key=lambda n: r[n]["J"])
    r["_wall_s"] = time.time() - t0
    return pkey(pt), r


def roll_param(name, tuned):
    base = tuned["_base"]
    return dict(base=(SIM_ARM.get(base, base), tuned[base]["param"]), M=M_ROLL,
                proxy="fresh" if name == "ROLL1F" else "move")


def block_stats(o, timing):
    """Per-block summary of a run (all per-episode quantities averaged over the block)."""
    st = dict(J=float(o["J"].mean()), sends=float(o["sends"].mean()), receipts=float(o["receipts"].mean()),
              stale_any=float(o["stale"].mean()))
    if "sends_k" in o:
        st["sends_k"] = o["sends_k"].mean(0).tolist()
        st["stale_k"] = o["stale_k"].mean(0).tolist()
        st["stale_run_len_k"] = (o["stale_steps_k"].sum(0) / np.maximum(o["stale_runs_k"].sum(0), 1)).tolist()
        sq = o["sends_q"].sum(0)
        st["send_frac_q"] = (sq / max(sq.sum(), 1)).tolist()
        st["left_t10_20_30"] = o["left_t"].mean(0).tolist()
    if timing is not None:
        st["timing"] = dict(timing)
        st["ms_per_decision"] = 1000 * timing["wall_s"] / max(timing["n_dec"], 1)
        st["ms_per_rollout_row"] = 1000 * timing["roll_s"] / max(timing["n_roll"], 1) if timing["n_roll"] else None
        st["rollout_row_frac"] = timing["n_roll"] / max(timing["n_dec"], 1)
    return st


def conf_job(args):
    pt, names, blocks, tuned, nb, eb = args[:6]
    sbase = args[6] if len(args) > 6 else CONF_BASE
    hz, K, reg, eps = pt
    t0 = time.time()
    out = {}
    sds = seeds_of(sbase, nb, eb)
    for b in blocks:
        data = P.make_data(sds[b], hz[0], hz[1], reg, eps)
        for n in names:
            if n == "REFKL" and reg != "R5b4":
                continue
            prm = roll_param(n, tuned) if n.startswith("ROLL") else tuned[n]["param"]
            tm = {}
            o = run(data, n, prm, K, record=True, timing=tm)
            out.setdefault(n, {})[b] = block_stats(o, tm)
    return dict(key=pkey(pt), names=list(names), blocks=list(blocks), res=out, wall_s=time.time() - t0)


# ------------------------------------------------------------------ statistics
def ci_from_blocks(bm):
    bm = np.asarray(bm, float)
    n = len(bm)
    m, se = bm.mean(), bm.std(ddof=1) / np.sqrt(n)
    q = stats.t.ppf(0.975, n - 1)
    return float(m), [float(m - q * se), float(m + q * se)]


def assemble(pts, tuned, conf_lines, nb):
    res = {}
    for ln in conf_lines:
        for n, byb in ln["res"].items():
            res.setdefault(ln["key"], {}).setdefault(n, {}).update({int(b): v for b, v in byb.items()})
    rows = []
    for pt in pts:
        k = pkey(pt)
        if k not in res:
            continue
        R, tp = res[k], tuned[k]
        complete = {n: v for n, v in R.items() if len(v) == nb}
        bm = {n: [complete[n][b]["J"] for b in range(nb)] for n in complete}
        J = {n: float(np.mean(v)) for n, v in bm.items()}
        row = dict(hx=pt[0][0], hy=pt[0][1], K=pt[1], regime=pt[2], eps=pt[3], J=J, J_blocks=bm,
                   params={n: tp[n]["param"] for n in tp if not n.startswith("_") and "param" in tp[n]},
                   pilotJ={n: tp[n]["J"] for n in tp if not n.startswith("_")},
                   base=tp["_base"], best_classical=tp["_best_classical"], contrasts={})

        def con(a, b):
            if a in bm and b in bm:
                m, ci = ci_from_blocks(np.array(bm[a]) - np.array(bm[b]))
                row["contrasts"][f"{a}-{b}"] = dict(mean=m, ci=ci)
        if "REFC" in bm and "nocomm" in bm:
            con("REFC", "nocomm")
            row["dV"] = row["contrasts"]["REFC-nocomm"]["mean"]
        for a in ("ROLL1", "ROLL2", "ROLL1F", "LT", "LTB", "MYO", "RFJ", "EoCR", "REFK"):
            con(a, "RFBJ")
        for a in ("ROLL1", "ROLL2", "ROLL1F", "LTB"):
            con(a, "LT")
        con("ROLL2", "ROLL1")
        con("ROLL1", "ROLL1F")
        con("REFKL", "REFK")
        b0 = tp["_base"]
        for a in ("ROLL1", "ROLL2"):
            con(a, b0)
            if f"{a}-{b0}" in row["contrasts"]:
                row["contrasts"][f"{a}-base"] = row["contrasts"][f"{a}-{b0}"]
        bc = tp["_best_classical"]
        for a in ("ROLL1", "ROLL2"):
            con(a, bc)
            if f"{a}-{bc}" in row["contrasts"]:
                row["contrasts"][f"{a}-best_classical"] = row["contrasts"][f"{a}-{bc}"]
        keys = ("sends", "sends_k", "stale_k", "stale_run_len_k", "send_frac_q", "left_t10_20_30", "receipts",
                "ms_per_decision", "ms_per_rollout_row", "rollout_row_frac")
        row["per_arm"] = {}
        for n, byb in complete.items():
            d = {}
            for kk in keys:
                vals = [byb[b].get(kk) for b in range(nb)]
                if all(v is not None for v in vals):
                    d[kk] = np.mean(np.array(vals, float), 0).tolist()
            d["wall_s"] = float(sum(byb[b]["timing"]["wall_s"] for b in range(nb)))
            row["per_arm"][n] = d
        rows.append(row)
    return rows


MATCHED = [((0.12, 0.03), (0.075, 0.075)), ((0.24, 0.06), (0.15, 0.15)), ((0.03, 0.12), (0.075, 0.075))]
DID = (("LT", "RFBJ"), ("LTB", "RFBJ"), ("MYO", "RFBJ"), ("ROLL1", "RFBJ"), ("ROLL1", "LT"), ("ROLL1", "base"))


def asym_vs_matched(rows):
    """Difference in differences: contrast at the asymmetric point minus the same contrast at its mean-matched
    symmetric control (same K, regime, eps 0). Confirmatory seeds are shared across points, so block means are
    paired; 95% t interval over the 5 blocks."""
    idx = {(r["hx"], r["hy"], r["K"], r["regime"], r["eps"]): r for r in rows}
    out = []
    for (ha, hm) in MATCHED:
        for K in KS:
            for reg in REGS:
                ra, rm = idx.get((*ha, K, reg, 0.0)), idx.get((*hm, K, reg, 0.0))
                if ra is None or rm is None:
                    continue
                d = dict(asym=list(ha), matched=list(hm), K=K, regime=reg)
                for a, b in DID:
                    ba, bm_ = (ra["base"], rm["base"]) if b == "base" else (b, b)
                    need = [(ra, a), (ra, ba), (rm, a), (rm, bm_)]
                    if all(n in r["J_blocks"] for r, n in need):
                        x = (np.array(ra["J_blocks"][a]) - np.array(ra["J_blocks"][ba])
                             - np.array(rm["J_blocks"][a]) + np.array(rm["J_blocks"][bm_]))
                        m, ci = ci_from_blocks(x)
                        d[f"{a}-{b}"] = dict(mean=m, ci=ci)
                out.append(d)
    return out


# ------------------------------------------------------------------ orchestration
def cost_est(pt, name):
    hz, K, reg, eps = pt
    w = (hz[0] + hz[1]) * (1 + K / 2)
    return {"ROLL2": 4.0, "ROLL1": 1.0, "ROLL1F": 1.0}.get(name, 0.05) * w


def main_run(args):
    out_dir, pts = OUT, points()
    eb, npb, nb, pbase, cbase = EB, NPB, NB, PILOT_BASE, CONF_BASE
    if args.tiny:                       # orchestration check only (smoke seeds, 2 points, 16-episode blocks)
        out_dir = os.path.join(OUT, "smoke", "tiny")
        pts = [((0.24, 0.06), 2, "R5b4", 0.0), ((0.03, 0.03), 2, "R3", 0.0)]
        eb, pbase, cbase = 16, SMOKE_PILOT_BASE, SMOKE_CONF_BASE
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    f_pilot = os.path.join(out_dir, "step0d_pilot.json")
    f_conf = os.path.join(out_dir, "step0d_conf.jsonl")
    with Pool(args.procs, maxtasksperchild=1) as pool:
        if args.resume and os.path.exists(f_pilot):
            tuned = json.load(open(f_pilot))["tuned"]
            tuned = {k: _detuple(v) for k, v in tuned.items()}
            print(f"pilot loaded ({len(tuned)} points)", flush=True)
        else:
            tuned = {}
            jobs = sorted([(pt, npb, eb, pbase) for pt in pts], key=lambda j: -(sum(j[0][0])))
            for k, r in pool.imap_unordered(pilot_job, jobs):
                tuned[k] = r
                print(f"pilot {len(tuned)}/{len(pts)} {k} base={r['_base']} best={r['_best_classical']} "
                      f"{r['_wall_s']:.0f}s total {time.time() - t0:.0f}s", flush=True)
            json.dump(jsonable(dict(design="a1-2-pref-design.md section 8", tuned=tuned, M_ROLL=M_ROLL,
                                    wall_s=time.time() - t0)), open(f_pilot, "w"))
        done = set()
        if args.resume and os.path.exists(f_conf):
            for ln in open(f_conf):
                d = json.loads(ln)
                for n in d["names"]:
                    for b in d["blocks"]:
                        done.add((d["key"], n, b))
        jobs = []
        for pt in pts:
            k = pkey(pt)
            if not all((k, n, b) in done for n in THR_ARMS for b in range(nb) if not (n == "REFKL" and pt[2] != "R5b4")):
                jobs.append((pt, THR_ARMS, list(range(nb)), tuned[k], nb, eb, cbase))
            for n in roll_arms(pt):
                for b in range(nb):
                    if (k, n, b) not in done:
                        jobs.append((pt, (n,), [b], tuned[k], nb, eb, cbase))
        jobs.sort(key=lambda j: -max(cost_est(j[0], n) for n in j[1]))
        print(f"confirmatory jobs: {len(jobs)}", flush=True)
        with open(f_conf, "a") as fc:
            for i, r in enumerate(pool.imap_unordered(conf_job, jobs)):
                fc.write(json.dumps(jsonable(r)) + "\n")
                fc.flush()
                print(f"conf {i + 1}/{len(jobs)} {r['key']} {','.join(r['names'])} b{r['blocks']} "
                      f"{r['wall_s']:.0f}s total {time.time() - t0:.0f}s", flush=True)
    lines = [json.loads(ln) for ln in open(f_conf)]
    rows = assemble(pts, tuned, lines, nb)
    json.dump(jsonable(dict(design="a1-2-pref-design.md section 8", M_ROLL=M_ROLL, grid=rows,
                            asym_vs_matched=asym_vs_matched(rows), wall_s=time.time() - t0)),
              open(os.path.join(out_dir, "step0d.json"), "w"))
    print_rows(rows)
    print(f"done {time.time() - t0:.0f}s", flush=True)


def _detuple(r):
    for n, v in r.items():
        if isinstance(v, dict) and isinstance(v.get("param"), list):
            v["param"] = tuple(v["param"])
            if "grid" in v:
                v["grid"] = [tuple(g) if isinstance(g, list) else g for g in v["grid"]]
    return r


def print_rows(rows):
    for r in rows:
        J = r["J"]
        c = r["contrasts"]
        s = (f"hx={r['hx']:g} hy={r['hy']:g} K={r['K']} {r['regime']} eps={r['eps']:g} dV={r.get('dV', float('nan')):.3f} "
             + " ".join(f"{n}={J[n]:.4f}" for n in ("RFBJ", "MYO", "LT", "LTB", "ROLL1", "ROLL2", "ROLL1F") if n in J)
             + f" base={r['base']}")
        for kk in ("LT-RFBJ", "ROLL1-RFBJ", "ROLL1-LT", "ROLL2-ROLL1", "ROLL1-ROLL1F"):
            if kk in c:
                s += f" {kk}={c[kk]['mean']:+.4f}[{c[kk]['ci'][0]:+.4f},{c[kk]['ci'][1]:+.4f}]"
        print(s, flush=True)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k) if not isinstance(k, str) else k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


# ------------------------------------------------------------------ smoke and timing
def smoke(args):
    out = os.path.join(OUT, "smoke")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    pt = ((0.24, 0.06), 4, "R5b4", 0.0)
    nbp, ebp, nbc, ebc = 2, 100, 5, 40
    k, tuned = pilot_job((pt, nbp, ebp, SMOKE_PILOT_BASE))
    print(f"smoke pilot {time.time() - t0:.0f}s base={tuned['_base']} best={tuned['_best_classical']}", flush=True)
    for n in ("EoCR", "RFJ", "RFBJ", "MYO", "LT", "LTB", "REFK", "REFKL"):
        print(f"  pilot {n:5s} param={tuned[n]['param']} J={tuned[n]['J']:.4f}", flush=True)
    names = list(THR_ARMS) + ["ROLL1", "ROLL2", "ROLL1F"]
    r = conf_job((pt, names, list(range(nbc)), tuned, nbc, ebc, SMOKE_CONF_BASE))
    rows = assemble([pt], {k: tuned}, [r], nbc)
    row = rows[0]
    print(f"smoke confirmatory (5 x {ebc} episodes) {time.time() - t0:.0f}s", flush=True)
    for n, J in row["J"].items():
        pa = row["per_arm"][n]
        print(f"  {n:7s} J={J:.4f} sends={pa['sends']:.2f} sends_k={np.round(pa['sends_k'], 2).tolist()} "
              f"stale_k={np.round(pa['stale_k'], 3).tolist()} run_len_k={np.round(pa['stale_run_len_k'], 2).tolist()} "
              f"frac_q={np.round(pa['send_frac_q'], 2).tolist()} left={np.round(pa['left_t10_20_30'], 2).tolist()} "
              f"ms/dec={pa['ms_per_decision']:.3f}" + (f" ms/row={pa['ms_per_rollout_row']:.2f} "
                                                      f"row_frac={pa['rollout_row_frac']:.3f}"
                                                      if pa.get("ms_per_rollout_row") else ""), flush=True)
    for kk, v in row["contrasts"].items():
        print(f"  {kk:22s} {v['mean']:+.4f} [{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}]", flush=True)
    # M comparison for ROLL1 on the same 200 episodes (paired)
    data = P.make_data(np.concatenate(seeds_of(SMOKE_CONF_BASE, nbc, ebc)), *pt[0], pt[2], pt[3])
    mres = {}
    for M in args.smoke_M:
        prm = dict(roll_param("ROLL1", tuned), M=M)
        tm = {}
        o = run(data, "ROLL1", prm, pt[1], timing=tm)
        mres[M] = dict(J=float(o["J"].mean()), J_ep=o["J"], ms_row=1000 * tm["roll_s"] / max(tm["n_roll"], 1))
        print(f"  ROLL1 M={M:4d} J={mres[M]['J']:.4f} ms/row={mres[M]['ms_row']:.2f}", flush=True)
    Ms = list(args.smoke_M)
    for a, b in zip(Ms[1:], Ms[:-1]):
        dlt = mres[a]["J_ep"] - mres[b]["J_ep"]
        print(f"  ROLL1 M{a}-M{b} = {dlt.mean():+.4f} (se {dlt.std(ddof=1) / np.sqrt(len(dlt)):.4f})", flush=True)
    json.dump(jsonable(dict(point=pkey(pt), tuned=tuned, row=row,
                            M_cmp={str(M): dict(J=v["J"], ms_row=v["ms_row"]) for M, v in mres.items()},
                            wall_s=time.time() - t0)), open(os.path.join(out, "step0d_smoke.json"), "w"))
    print(f"smoke done {time.time() - t0:.0f}s", flush=True)


def timing_job(pt):
    hz, K, reg, eps = pt
    data = P.make_data(TIMING_BASE + np.arange(100), hz[0], hz[1], reg, eps)    # timing only
    tw = {}
    run(data, "RFBJ", 0.5, K, timing=tw)
    tr = {}
    run(data, "ROLL1", dict(base=("RFB", 0.5), M=M_ROLL), K, timing=tr)
    tr2 = {}
    if "ROLL2" in roll_arms(pt):
        run(P.slice_data(data, slice(0, 25)), "ROLL2", dict(base=("RFB", 0.5), M=M_ROLL), K, timing=tr2)
    return pkey(pt), dict(w7_s_per_ep=tw["wall_s"] / 100, roll1_s_per_ep=tr["wall_s"] / 100,
                          roll2_s_per_ep=(tr2["wall_s"] / 25) if tr2 else 0.0, roll_arms=roll_arms(pt), reg=reg)


def timing(args):
    t0 = time.time()
    pts = points()
    with Pool(args.procs) as pool:
        res = dict(pool.map(timing_job, pts))
    n_w7_pilot = len(P.THETAS) * 2 + len(P.THETAS_LT) * (len(P.HS_LT) + 1)       # RFBJ, MYO, LT, LTB
    pilot = sum(r["w7_s_per_ep"] * n_w7_pilot * NPB * EB * 1.15 for r in res.values())   # +15% W1 arms
    conf_thr = sum(r["w7_s_per_ep"] * 4 * NB * EB * 1.3 for r in res.values())
    roll1 = sum(r["roll1_s_per_ep"] * NB * EB for r in res.values())
    roll1f = sum(r["roll1_s_per_ep"] * NB * EB for r in res.values() if "ROLL1F" in r["roll_arms"])
    roll2 = sum(r["roll2_s_per_ep"] * NB * EB for r in res.values())
    tot = pilot + conf_thr + roll1 + roll1f + roll2
    for k, r in sorted(res.items()):
        print(f"{k:34s} w7 {1000 * r['w7_s_per_ep']:.1f} ms/ep  roll1 {1000 * r['roll1_s_per_ep']:.0f} ms/ep  "
              f"roll2 {1000 * r['roll2_s_per_ep']:.0f} ms/ep", flush=True)
    print(f"CPU-seconds estimate: pilot {pilot:.0f}, confirmatory threshold arms {conf_thr:.0f}, ROLL1 {roll1:.0f}, "
          f"ROLL1F {roll1f:.0f}, ROLL2 {roll2:.0f}; total {tot:.0f} = {tot / 3600:.1f} CPU-h; "
          f"at {args.procs} procs ~{tot / args.procs / 3600:.1f} h wall (timing run {time.time() - t0:.0f}s)",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--tiny", action="store_true", help="orchestration check only (smoke seeds; smoke/tiny)")
    ap.add_argument("--smoke-M", type=int, nargs="+", default=[128, 256, 512])
    args = ap.parse_args()
    if args.smoke:
        smoke(args)
    elif args.timing:
        timing(args)
    else:
        main_run(args)


if __name__ == "__main__":
    main()
