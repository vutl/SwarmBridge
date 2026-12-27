"""A-D active sensing (PROBE) study driver (draft pre-registration 2026-12-15_cisdm/pref6-prereg.md).

Every sensing arm runs the C0c send policy (pref5 ROLL1, imag 'obs', 0d base continuation per point, M = 256, CRN
rollout streams) and differs only in the PROBE rule, the probe kind (L link / K knowledge / J joint) and the costs.
References on the same seeds: C0c (= 'never'), nocomm, and the privileged current-state arms P_F / P_v / P_Fvw (pref5
wmode pF / pv / priv; open continuation; motivation only, not achievable bounds).
Seeds: confirmatory 24,000,000 + 10,000 b + e (5 blocks x 2,000), pilot / tuning 25,000,000 + 10,000 b + e.
Stages:
  smoke    one point, tiny blocks, timing (seeds 12,970,000: smoke range, never used for results)
  pilot    tuning of periodic P and the uncertainty-trigger window per (point, kind) on pilot seeds -> pilot_tuned.json
  main     confirmatory grid (MAIN_POINTS x MAIN_ARMS) using pilot_tuned.json
  variants confirmatory subset (VAR_POINTS): responder cost, Bad-state detection, delay 2, kappa sweep
  mini     reduced exact DP (PRef-mini + PROBE) grid, single process
Output runs/swarmwm/a1/pref6/plan_<stage>.jsonl, one line per (point, arm, block); --resume skips finished lines.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pref4 as P4  # noqa: E402
import pref5 as P5  # noqa: E402
import pref6 as P6  # noqa: E402
import pref_mini as PM  # noqa: E402
import pref_step0d as D  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
RES = os.path.join(ROOT, "runs", "swarmwm", "a1", "pref6")
CONF_BASE, PILOT_BASE, SMOKE_BASE, EB, NB = 24_000_000, 25_000_000, 12_970_000, 2000, 5
PILOT_EB, PILOT_NB = 500, 2
HZ9 = [(0.03, 0.03), (0.06, 0.06), (0.12, 0.03), (0.24, 0.06)]
MAIN_POINTS = ([(hz, K, "R5b4", 0.0) for hz in HZ9 for K in (2, 4, 6)]              # section 9d (burst)
               + [(hz, 4, "R3", 0.0) for hz in HZ9])                                # i.i.d.: link-probe no-value control
VAR_POINTS = [((0.12, 0.03), 4, "R5b4", 0.0), ((0.24, 0.06), 4, "R5b4", 0.0), ((0.24, 0.06), 2, "R5b4", 0.0),
              ((0.24, 0.06), 4, "R3", 0.0)]
KP_MAIN = 1 / 16
BUDGET_MAIN = "dither"      # proposed (prereg open question 1): cost proportional in expectation; strict / credit variants
PERIODS = (2, 4, 8)
UT_WIN = ((0.1, 0.5), (0.2, 0.8), (0.05, 0.95))
EVSI_LEAN_POINTS = [(hz, 4, "R5b4", 0.0) for hz in HZ9] + [((0.12, 0.03), 4, "R3", 0.0), ((0.24, 0.06), 4, "R3", 0.0)]
REF_ARMS = {"C0c": None, "nocomm": None, "P_F": "pF", "P_v": "pv", "P_Fvw": "priv"}


def arm(policy, kind, kp=KP_MAIN, kr=0.0, dB=0.0, delay=1, sense=None, budget=BUDGET_MAIN):
    return dict(policy=policy, sense=sense or {},
                probe=dict(kind=kind, kp=kp, kr=kr, dB=dB, delay=delay, budget=budget))


def kname(kp):
    return f"k{round(1 / kp)}" if kp > 0 else "k0"


def main_arms():
    """Sensing arms of the main stage (heuristic arms get their tuned sense parameters from the pilot)."""
    a = {}
    for kind in "LKJ":
        a[f"ROLL_{kind}"] = arm("roll", kind)
    a["EVSI_J"] = arm("evsi", "J")
    a["EVSI_K"] = arm("evsi", "K")
    a["UTF_J"] = arm("ut", "J", sense="tuned:utF")
    a["UTV_K"] = arm("ut", "K", sense="tuned:utV")
    a["PER_J"] = arm("periodic", "J", sense="tuned:per")
    a["ROLL_J_k4"] = arm("roll", "J", kp=1 / 4)
    return a


def var_arms():
    a = {}
    for kp in (1 / 32, 1 / 8, 1 / 2):
        a[f"ROLL_J_{kname(kp)}"] = arm("roll", "J", kp=kp)
    a["ROLL_J_kr"] = arm("roll", "J", kr=KP_MAIN)
    a["ROLL_J_dB"] = arm("roll", "J", dB=0.5)
    a["ROLL_J_d2"] = arm("roll", "J", delay=2)
    a["EVSI_J_kr"] = arm("evsi", "J", kr=KP_MAIN)
    a["EVSI_J_dB"] = arm("evsi", "J", dB=0.5)
    a["EVSI_J_d2"] = arm("evsi", "J", delay=2)
    a["ROLL_J_strict"] = arm("roll", "J", budget="strict")
    a["EVSI_J_strict"] = arm("evsi", "J", budget="strict")
    a["ROLL_J_credit"] = arm("roll", "J", budget="credit")
    return a


def pilot_arms():
    a = {}
    for kind in ("J", "K"):
        for P in PERIODS:
            a[f"PER_{kind}_P{P}"] = arm("periodic", kind, sense=dict(P=P))
        for var in ("F", "v"):
            for lo, hi in UT_WIN:
                a[f"UT{var.upper()}_{kind}_{lo:g}-{hi:g}"] = arm("ut", kind, sense=dict(var=var, lo=lo, hi=hi))
    return a


def resolve_sense(name, spec, pk):
    s = spec["sense"]
    if isinstance(s, str) and s.startswith("tuned:"):
        tuned = json.load(open(os.path.join(RES, "pilot_tuned.json")))[pk]
        return tuned[s.split(":")[1] + "_" + spec["probe"]["kind"]]
    return s


def run_block(args):
    pt, name, spec, b, eb, sbase, M = args
    tuned0d = json.load(open(os.path.join(ROOT, "runs", "swarmwm", "a1", "pref", "step0d_pilot.json")))["tuned"]
    tp = tuned0d[D.pkey(pt)]
    hz, K, reg, eps = pt
    data = P4.make_data(sbase + 10_000 * b + np.arange(eb), hz[0], hz[1], reg, eps)
    timing = {}
    t0 = time.time()
    prm = D.roll_param("ROLL1", tp) | dict(M=M)
    extra = {}
    if name == "nocomm":
        o = P5.run_chunked5(data, "nocomm", None, K, chunk=1000, record=True, timing=timing)
    elif name in REF_ARMS:
        kw = dict(imag="obs") if name == "C0c" else dict(wmode=REF_ARMS[name])
        o = P5.run_chunked5(data, "ROLL1", prm, K, chunk=1000, record=True, timing=timing, **kw)
    else:
        sense = resolve_sense(name, spec, D.pkey(pt))
        o = P6.run_chunked6(data, prm, K, chunk=1000, policy=spec["policy"], sense=sense, probe=spec["probe"],
                            record=True, timing=timing)
        extra = dict(probes=float(o["probes"].mean()), probe_budget=float(o["probe_budget"].mean()),
                     out_G=float(o["out_G"].mean()), out_B=float(o["out_B"].mean()), out_N=float(o["out_N"].mean()),
                     paid_r=float(o["paid_r"].sum(1).mean() / P6.N), sense=sense, spec=spec)
    return dict(point=D.pkey(pt), arm=name, block=b, eb=eb, base=sbase, M=M, J=float(o["J"].mean()),
                J_sq=float((o["J"] ** 2).mean()), sends=float(o["sends"].mean()),
                sends_k=o["sends_k"].mean(0).tolist(), left_t=o["left_t"].mean(0).tolist(),
                dec_ms=1000 * timing.get("roll_s", 0.0) / max(timing.get("n_roll", 0), 1),
                n_roll=int(timing.get("n_roll", 0)), wall_s=time.time() - t0, **extra)


def jobs_for(stage, lean=False):
    """lean: EVSI arms only at EVSI_LEAN_POINTS, no EVSI_K; variants keep only EVSI_J_strict among EVSI arms."""
    if stage == "smoke":
        pt = ((0.24, 0.06), 4, "R5b4", 0.0)
        arms = {"ROLL_J": arm("roll", "J"), "ROLL_L": arm("roll", "L"), "ROLL_K": arm("roll", "K"),
                "EVSI_J": arm("evsi", "J"),
                "UTF_J": arm("ut", "J", sense=dict(var="F", lo=0.2, hi=0.8)),
                "PER_J": arm("periodic", "J", sense=dict(P=4))}
        return [(pt, n, s, b, 100, SMOKE_BASE, 256) for n, s in arms.items() for b in range(2)]
    if stage == "pilot":
        return [(pt, n, s, b, PILOT_EB, PILOT_BASE, 256) for pt in MAIN_POINTS
                for n, s in ({"C0c": None} | pilot_arms()).items() for b in range(PILOT_NB)]
    if stage == "main":
        arms = dict(REF_ARMS) | main_arms()
        keep = (lambda pt, n: not (n.startswith("EVSI") and (n == "EVSI_K" or pt not in EVSI_LEAN_POINTS))) if lean \
            else (lambda pt, n: True)
        return [(pt, n, arms[n], b, EB, CONF_BASE, 256) for pt in MAIN_POINTS for n in arms if keep(pt, n)
                for b in range(NB)]
    if stage == "variants":
        return [(pt, n, s, b, EB, CONF_BASE, 256) for pt in VAR_POINTS for n, s in var_arms().items()
                if not (lean and n.startswith("EVSI") and n != "EVSI_J_strict") for b in range(NB)]
    raise ValueError(stage)


def tune_pilot():
    """Pilot selection: per (point, kind), the periodic P and the trigger window with the highest pilot mean J
    (ties -> the earlier entry of PERIODS / UT_WIN). Writes pilot_tuned.json."""
    rows = [json.loads(x) for x in open(os.path.join(RES, "plan_pilot.jsonl"))]
    acc = {}
    for r in rows:
        acc.setdefault((r["point"], r["arm"]), []).append(r["J"])
    out = {}
    for pt in MAIN_POINTS:
        pk = D.pkey(pt)
        out[pk] = {}
        for kind in ("J", "K"):
            for tag, cands in (("per", [(f"PER_{kind}_P{P}", dict(P=P)) for P in PERIODS]),
                               ("utF", [(f"UTF_{kind}_{lo:g}-{hi:g}", dict(var="F", lo=lo, hi=hi)) for lo, hi in UT_WIN]),
                               ("utV", [(f"UTV_{kind}_{lo:g}-{hi:g}", dict(var="v", lo=lo, hi=hi)) for lo, hi in UT_WIN])):
                js = [np.mean(acc.get((pk, n), [-np.inf])) for n, _ in cands]
                out[pk][f"{tag}_{kind}"] = cands[int(np.argmax(js))][1]
    json.dump(out, open(os.path.join(RES, "pilot_tuned.json"), "w"), indent=1)
    print(json.dumps(out)[:2000])


def _mini_cell_capped(c):
    """_mini_cell under PREF6_MINI_MAXGB (address-space limit): None = the cell needs more and is deferred."""
    gb = float(os.environ.get("PREF6_MINI_MAXGB", "0"))
    if gb > 0:
        resource.setrlimit(resource.RLIMIT_AS, (int(gb * 2**30),) * 2)
    try:
        return _mini_cell(c)
    except MemoryError:
        return None


def _mini_cell(c):
    regime, h, K, kind, kp, dB, budget = c
    m = PM.make_model(h, K, regime, T=10)
    t0 = time.time()
    pr = dict(kind=kind, e_rev=m["e"][0] if regime == "IID" else 0.3, dB=dB)
    r = P6.mini_policies_dither(m, pr, kp, n_u=4) if budget == "dither" else \
        P6.mini_policies(m, pr, kp, credit=budget == "credit")
    return dict(regime=regime, h=h, K=K, kind=kind, kp=kp, dB=dB, budget=budget, OPT_K=PM.Solver(m, info="K").opt(),
                OPT_KL=PM.Solver(m, info="KL").opt(), wall_s=time.time() - t0,
                peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, **r)


def _read_done(out, key):
    """Finished keys of a jsonl checkpoint. A line cut by a kill (no trailing newline / bad JSON) is truncated away
    first, so the next append starts on a clean line (21/12 runtime-reliability review)."""
    done = set()
    if not os.path.exists(out):
        return done
    raw = open(out, "rb").read()
    if raw and not raw.endswith(b"\n"):
        cut = raw.rfind(b"\n") + 1
        print(f"truncating partial last line of {out} ({len(raw) - cut} bytes)", flush=True)
        with open(out, "r+b") as f:
            f.truncate(cut)
        raw = raw[:cut]
    for line in raw.decode().splitlines():
        if line.strip():
            done.add(key(json.loads(line)))
    return done


def _check_complete(out, key, want, what):
    """Exit 3 (stage not flagged done by pref6_plan.sh) unless every expected key is in the checkpoint."""
    have = _read_done(out, key)
    miss = [w for w in want if w not in have]
    print(f"{what}: {len(want) - len(miss)}/{len(want)} expected lines present", flush=True)
    if miss:
        print(f"INCOMPLETE {what}: {len(miss)} missing, e.g. {miss[:3]}", flush=True)
        sys.exit(3)


def run_mini(procs):
    """Exact PRef-mini values (T = 10) for never / periodic / ut / evsi / OPT with probes, per kind and kappa.
    (d_B only matters for link kinds; the ut rule here has no cooldown: the mini value function is Markov in the
    belief.)"""
    out = os.path.join(RES, "plan_mini.jsonl")
    cells = [(regime, h, K, kind, kp, dB, budget) for regime in ("GE", "IID") for h in (0.05, 0.1, 0.2) for K in (2, 3)
             for kind in "LKJ" for kp in (0.0, 1 / 16, 1 / 4, 1 / 2) for dB in ((0.0,) if kind == "K" else (0.0, 0.5))
             for budget in ("dither", "strict", "credit") if not (kp == 0.0 and budget != "strict")]
    mkey = lambda r: (r["regime"], r["h"], r["K"], r["kind"], r["kp"], r["dB"], r["budget"])  # noqa: E731
    done = _read_done(out, mkey)
    allc = list(cells)
    cells = [c for c in cells if c not in done]
    # PREF6_MINI_K (e.g. "2") restricts the exact-DP mini cells to those K. 21/12: K = 3 cells need 3-3.6 GB each and
    # up to >1 h, which starved the A5 jobs in the 12 GB WSL; they are deferred and run later with PREF6_MINI_K=3.
    ks = os.environ.get("PREF6_MINI_K")
    if ks:
        cells = [c for c in cells if c[2] in {int(k) for k in ks.split(",")}]
        allc = [c for c in allc if c[2] in {int(k) for k in ks.split(",")}]
    # 27/12: one fresh process per cell (honest peak_rss_mb). A cell whose process is killed (out of memory) is reported and
    # left missing; multiprocessing.Pool waited forever for it (26/12 23:07). Light cells first: link kinds with a delay
    # reach 10 GB.
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures.process import BrokenProcessPool
    cells.sort(key=lambda c: (c[2], c[3] != "K", c[5], c[6] == "dither", c[4] == 0.0))
    assert procs == 1, "exact-DP cells run one at a time"
    max_s = 60 * float(os.environ.get("PREF6_MINI_MAXMIN", "0")) or None    # wall-clock limit per cell; 0 = none
    with open(out, "a") as fo:
        for c in cells:
            try:
                with ProcessPoolExecutor(1) as ex:
                    fut = ex.submit(_mini_cell_capped, c)
                    try:
                        r, why = fut.result(max_s), "needs more than PREF6_MINI_MAXGB"
                    except TimeoutError:    # 27/12: a cell at its memory cap spun for 13 h without failing
                        r, why = None, f"time limit {max_s:.0f} s (PREF6_MINI_MAXMIN)"
                        for p in list(ex._processes.values()):
                            p.kill()
            except BrokenProcessPool:
                r, why = None, "process killed (memory)"
            if r is None:
                print("DEFERRED", *c, why, flush=True)
                continue
            fo.write(json.dumps(r) + "\n")
            fo.flush()
            print(r["regime"], r["h"], r["K"], r["kind"], r["kp"], r["dB"], r["budget"],
                  {k: round(r[k], 4) for k in ("OPT_noprobe", "OPT_probe", "evsi", "OPT_KL")},
                  f"{r['wall_s']:.0f}s", flush=True)
    _check_complete(out, mkey, allc, f"mini K={ks or 'all'}")


def analyse(stage):
    """Per point and arm: mean J, sends, probes, probe budget; contrasts vs C0c (= never-sense) paired by block,
    95% t interval with df = NB - 1; sign counts over points. Writes plan_<stage>_analysis.json."""
    from scipy import stats
    rows = [json.loads(x) for x in open(os.path.join(RES, f"plan_{stage}.jsonl"))]
    if stage == "variants":
        rows += [json.loads(x) for x in open(os.path.join(RES, "plan_main.jsonl"))
                 if json.loads(x)["arm"] in ("C0c", "ROLL_J", "EVSI_J")]
    by = {}
    for r in rows:
        by.setdefault(r["point"], {}).setdefault(r["arm"], {})[r["block"]] = r
    out, signs = {}, {}
    for pk, arms in by.items():
        ref = arms.get("C0c", {})
        out[pk] = {}
        for a, blk in arms.items():
            bs = sorted(blk)
            rec = dict(J=float(np.mean([blk[b]["J"] for b in bs])), sends=float(np.mean([blk[b]["sends"] for b in bs])),
                       probes=float(np.mean([blk[b].get("probes", 0.0) for b in bs])),
                       probe_budget=float(np.mean([blk[b].get("probe_budget", 0.0) for b in bs])),
                       dec_ms=float(np.mean([blk[b]["dec_ms"] for b in bs])), nb=len(bs))
            common = [b for b in bs if b in ref]
            if a != "C0c" and len(common) >= 2:
                d = np.array([blk[b]["J"] - ref[b]["J"] for b in common])
                h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
                rec.update(dJ=float(d.mean()), lo=float(d.mean() - h), hi=float(d.mean() + h))
                s = signs.setdefault(a, [0, 0, 0])
                s[0 if rec["lo"] > 0 else (2 if rec["hi"] < 0 else 1)] += 1
            out[pk][a] = rec
    res = dict(points=out, signs_vs_C0c=signs)
    json.dump(res, open(os.path.join(RES, f"plan_{stage}_analysis.json"), "w"), indent=1)
    for a, s in sorted(signs.items()):
        print(f"{a:14s} CI>0 / incl 0 / CI<0 : {s[0]:2d} / {s[1]:2d} / {s[2]:2d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["smoke", "pilot", "tune", "main", "variants", "mini", "analyse"],
                    default="smoke")
    ap.add_argument("--of", default="main", help="stage to analyse")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--lean", action="store_true", help="cheaper EVSI coverage (prereg section 9)")
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    if a.stage == "tune":
        return tune_pilot()
    if a.stage == "mini":
        return run_mini(a.procs)
    if a.stage == "analyse":
        return analyse(a.of)
    out = os.path.join(RES, f"plan_{a.stage}.jsonl")
    js = jobs_for(a.stage, a.lean)
    bkey = lambda r: (r["point"], r["arm"], r["block"])  # noqa: E731
    done = _read_done(out, bkey) if a.resume else set()
    want = [(D.pkey(j[0]), j[1], j[3]) for j in js]
    js = [j for j in js if (D.pkey(j[0]), j[1], j[3]) not in done]
    cost = {"EVSI": 8, "ROLL": 3}
    js.sort(key=lambda j: -cost.get(j[1].split("_")[0], 1))
    t0 = time.time()
    with Pool(a.procs) as pool, open(out, "a") as fo:
        for i, r in enumerate(pool.imap_unordered(run_block, js)):
            fo.write(json.dumps(r) + "\n")
            fo.flush()
            print(f"{i + 1}/{len(js)} {r['point']} {r['arm']} b{r['block']} J={r['J']:.4f} "
                  f"probes={r.get('probes', 0):.2f} dec_ms={r['dec_ms']:.2f} {r['wall_s']:.0f}s "
                  f"total {time.time() - t0:.0f}s", flush=True)
    _check_complete(out, bkey, want, a.stage)
    print("done", flush=True)


if __name__ == "__main__":
    main()
