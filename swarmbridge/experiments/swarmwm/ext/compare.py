"""External benchmark: first communication-policy comparison (external-benchmark.md s8, pre-declared 16/12).

  run      per point: tune every family on 2,000 pilot episodes (seeds 27M), then 5 confirmatory blocks x 2,000
           episodes (seeds 26,010,000+) for all policies incl. privileged variants and the oracle-listener reference.
           One JSON line per point in <out.jsonl>; points already present are skipped (resumable).
  analyse  contrasts paired by block (95% t, df 4), decomposition, win/tie/loss -> <summary.json> + printed table.
Usage (WSL): python -I compare.py run <out.jsonl> <procs> | python -I compare.py analyse <out.jsonl> <summary.json>
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import policies as P  # noqa: E402
import speaker_listener as S  # noqa: E402

PILOT, CONF, NE, NB = 27_000_000, 26_010_000, 2000, 5   # 26,000,000-26,000,399 were seen by the 16/12 smoke
T95_4 = 2.776


def points():
    pts = []
    for loss in ("R1", "R3", "R5b4"):
        for B in (1, 2, 4, np.inf):
            for h in (0.0, 0.02, 0.05, 0.1):
                pts.append(dict(loss=loss, B=B, h=h, delay=0))
            pts.append(dict(loss=loss, B=B, h=0.05, delay="u"))
    return pts


def key(pt):
    return f"{pt['loss']}|B{pt['B']}|h{pt['h']}|d{pt['delay']}"


def cfg_of(pt):
    return S.Cfg(B=pt["B"], loss=pt["loss"], h=pt["h"], delay=pt["delay"])


def run_point(pt):
    t0 = time.time()
    cfg = cfg_of(pt)
    pilot = np.arange(PILOT, PILOT + NE)
    p_hat = min(cfg.loss_p(), 0.9)
    fams = {
        "periodic": [(P_, lambda P_=P_: S.Periodic(P_)) for P_ in (1, 2, 3, 5, 8, 12)],
        "onchange": [(to, lambda to=to: S.SendOnChange(to)) for to in (1, 2, 3, 5, 25)],
        "voi": [(tau, lambda tau=tau: S.MyopicVoI(tau, p_hat=p_hat, d_hat=cfg.dmax())) for tau in (0.1, 0.2, 0.3, 0.5, 0.7)],
        "bayes": [(lam, lambda lam=lam: P.Bayes(lam)) for lam in (0, 0.05, 0.1, 0.2, 0.5, 1, 2, 4, 8)],
    }
    tuned, tune_log = {}, {}
    for fam, grid in fams.items():
        vals = [(par, S.evaluate(mk(), cfg, pilot)["mean_return"]) for par, mk in grid]
        tune_log[fam] = vals
        tuned[fam] = max(vals, key=lambda x: x[1])[0]
    to = tuned["onchange"]
    vals = [(lam, S.evaluate(P.Rollout(lam, timeout=to, M=16), cfg, pilot)["mean_return"]) for lam in (0, 0.3, 1, 3)]
    tune_log["rollout"] = vals
    tuned["rollout"] = max(vals, key=lambda x: x[1])[0]
    lb, lr = tuned["bayes"], tuned["rollout"]
    pols = {"never": lambda: S.Never(), "first": lambda: P.NeverAfterFirst(),
            "periodic": lambda: S.Periodic(tuned["periodic"]), "onchange": lambda: S.SendOnChange(to),
            "voi": lambda: S.MyopicVoI(tuned["voi"], p_hat=p_hat, d_hat=cfg.dmax())}
    for sfx, ph, pc in (("", False, False), ("_H", True, False), ("_C", False, True), ("_HC", True, True)):
        pols["bayes" + sfx] = lambda ph=ph, pc=pc: P.Bayes(lb, priv_held=ph, priv_chan=pc)
        pols["rollout" + sfx] = lambda ph=ph, pc=pc: P.Rollout(lr, timeout=to, M=16, priv_held=ph, priv_chan=pc)
    res = {k: dict(ret=[], sends=[], bits=[], acks=[]) for k in list(pols) + ["oracle_listener"]}
    for b in range(NB):
        seeds = np.arange(CONF + NE * b, CONF + NE * (b + 1))
        for name, mk in pols.items():
            r = S.rollout(mk(), cfg, seeds)
            for k_, v_ in (("ret", r["ret"]), ("sends", r["sends"]), ("bits", r["bits"]), ("acks", r["acks"])):
                res[name][k_].append(float(np.mean(v_)))
        r = S.rollout(S.Never(), cfg, seeds, listener="oracle")
        res["oracle_listener"]["ret"].append(float(r["ret"].mean()))
        for k_ in ("sends", "bits", "acks"):
            res["oracle_listener"][k_].append(0.0)
    return dict(key=key(pt), point={k: (str(v) if not isinstance(v, (int, float)) or v == np.inf else v) for k, v in pt.items()},
                tuned=tuned, tune_log=tune_log, blocks=res, wall_s=time.time() - t0)


def run(out, procs):
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["key"] for l in open(out) if l.strip()}
    todo = [p for p in points() if key(p) not in done]
    print(f"{len(todo)} points to run ({len(done)} done)", flush=True)
    with Pool(procs) as pool:
        for r in pool.imap_unordered(run_point, todo):
            with open(out, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(f"{r['key']} done {r['wall_s']:.0f}s tuned {r['tuned']}", flush=True)


def ci(x):
    x = np.asarray(x, float)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    return [float(m), float(m - T95_4 * se), float(m + T95_4 * se)]


def wtl(c):
    return "win" if c[1] > 0 else "loss" if c[2] < 0 else "tie"


def analyse(src, out):
    rows = [json.loads(l) for l in open(src) if l.strip()]
    summ = {"points": {}, "wtl": {}}
    pols = None
    for r in rows:
        bl = r["blocks"]
        pols = pols or [k for k in bl if k != "oracle_listener"]
        pt = {"tuned": r["tuned"], "mean": {k: {m: float(np.mean(v[m])) for m in ("ret", "sends", "bits")} for k, v in bl.items()},
              "contrast": {}}
        for base in ("onchange", "bayes"):
            for k in pols:
                if k == base:
                    continue
                c = ci(np.array(bl[k]["ret"]) - np.array(bl[base]["ret"]))
                pt["contrast"][f"{k} - {base}"] = c
                summ["wtl"].setdefault(f"{k} - {base}", {"win": 0, "tie": 0, "loss": 0})[wtl(c)] += 1
        for fam in ("bayes", "rollout"):
            b0 = np.array(bl[fam]["ret"])
            for sfx in ("_H", "_C", "_HC"):
                c = ci(np.array(bl[fam + sfx]["ret"]) - b0)
                pt["contrast"][f"{fam}{sfx} - {fam}"] = c
                if fam != "bayes":   # 'bayes_* - bayes' is already counted in the base loop (21/12: was counted twice)
                    summ["wtl"].setdefault(f"{fam}{sfx} - {fam}", {"win": 0, "tie": 0, "loss": 0})[wtl(c)] += 1
            inter = np.array(bl[fam + "_HC"]["ret"]) - np.array(bl[fam + "_H"]["ret"]) - np.array(bl[fam + "_C"]["ret"]) + b0
            pt["contrast"][f"{fam} interaction HC-H-C+0"] = ci(inter)
        summ["points"][r["key"]] = pt
    agg = {}
    for name in summ["wtl"]:
        vals = [p["contrast"][name][0] for p in summ["points"].values() if name in p["contrast"]]
        agg[name] = dict(mean=float(np.mean(vals)), **summ["wtl"][name])
    summ["aggregate"] = agg
    json.dump(summ, open(out, "w"), indent=1)
    print(f"{len(rows)} points")
    for name, a in agg.items():
        print(f"{name:28s} mean {a['mean']:+.3f}  w/t/l {a['win']}/{a['tie']}/{a['loss']}")


def supp_point(r):
    """s8 supplement (declared 16/12 after 12/60 points, see s8e): in-flight-aware privileged Bayes (_He, _HCe) on the
    delay points, same tuned lambda and confirmatory seeds as the main run."""
    pt = r["point"]
    cfg = S.Cfg(B=float(pt["B"]) if pt["B"] in ("inf", np.inf) else pt["B"], loss=pt["loss"], h=pt["h"], delay=pt["delay"])
    lb = r["tuned"]["bayes"]
    res = {}
    for name, pc in (("bayes_He", False), ("bayes_HCe", True)):
        res[name] = dict(ret=[], sends=[], bits=[], acks=[])
        for b in range(NB):
            seeds = np.arange(CONF + NE * b, CONF + NE * (b + 1))
            o = S.rollout(P.Bayes(lb, priv_held=True, priv_chan=pc, inflight=True), cfg, seeds)
            for k_ in ("ret", "sends", "bits", "acks"):
                res[name][k_].append(float(np.mean(o[k_])))
    return dict(key=r["key"], blocks=res)


def supp(src, out, procs):
    rows = [json.loads(l) for l in open(src) if l.strip()]
    rows = [r for r in rows if str(r["point"]["delay"]) != "0"]
    with Pool(procs) as pool, open(out, "w") as f:
        for s in pool.imap_unordered(supp_point, rows):
            f.write(json.dumps(s) + "\n")
            print(s["key"], "supp done", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1] == "supp":
        supp(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        analyse(sys.argv[2], sys.argv[3])
