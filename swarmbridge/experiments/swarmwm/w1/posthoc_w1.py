"""G-W2 post-hoc (val): smoother statistics than the full AMOTA bootstrap.

Why: AMOTA averages MOTAR over 40 recall levels (0.1..1 in steps of ~0.023); levels above the arm's max recall count 0.
In a scene resample an arm can reach or miss one more level, which moves AMOTA by ~0.017 at once. Arm differences in
this study are smaller than that step, so the full bootstrap of the AMOTA difference is lumpy and lopsided.
Two extra summaries, both on the same tracker runs as run_w1.py (same code, same detections):
  1. fixed-threshold AMOTA: score thresholds frozen at the arm's full-sample values (official compute_thresholds),
     counts resampled by scene -> smooth paired bootstrap of the AMOTA difference given the thresholds;
  2. threshold-free counts (every output track, no score threshold): IDS, FP, FN, FRAG, MOTA_all = 1 - (FN + IDS + FP)/GT,
     additive over scenes -> paired scene bootstrap.
Also: coasting-box diagnostics, latency, and model seed 1 for chosen arms.
Usage: python -I posthoc_w1.py <gt_val.pkl> <det_val root> <out.json> --confs ARM@MM[@sSEED] ...
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "w0"))
import evalfast as EF  # noqa: E402
import tracker as TK  # noqa: E402
from run_w1 import ARMS, W0, norm_consts, calib_factor, load_dets, frames_for_eval  # noqa: E402


def motar_amota(C, th):
    o, res = EF.summarize(C, th)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gt"); ap.add_argument("det_root"); ap.add_argument("out")
    ap.add_argument("--confs", nargs="+", required=True)
    ap.add_argument("--timebase", default="/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/data_audit/timebase_trainval.json")
    ap.add_argument("--cache", default="/home/uservutl/work/swarmwm/w1")
    ap.add_argument("--nboot", type=int, default=2000); ap.add_argument("--max_scenes", type=int, default=0)
    a = ap.parse_args()
    t_start = time.time()
    tb = json.load(open(a.timebase))
    G = EF.load_gt(a.gt)
    scenes = sorted(G)[:a.max_scenes] if a.max_scenes else sorted(G)
    uavs = [0, 1, 2, 3, 4]
    tok2sf = {t: (s, f) for s in scenes for f, t in enumerate(G[s]["tokens"])}
    dets = {j: load_dets(a.det_root, j, tok2sf) for j in uavs}
    mF, sF = norm_consts(os.path.join(a.cache, "norm_train.npz"))
    sN = np.array([20.0, 20.0, 5.0, 5.0, 1.0], np.float32)
    preds = {}
    res = {"scenes": scenes, "conf": {}}
    store = {}
    for conf in a.confs:
        parts = conf.split("@")
        arm, mm = parts[0], int(parts[1][2:])
        seed = int(parts[2][1:]) if len(parts) > 2 else 0
        spec = ARMS[arm]
        kw = dict(coast=spec["coast"], assoc=spec["assoc"], out_mode=spec["out_mode"], max_miss=mm)
        if spec["model"]:
            key = (spec["model"], seed)
            if key not in preds:
                preds[key] = TK.Predictor(spec["model"], os.path.join(W0, "run1", f"{spec['model']}_s{seed}.pt"), mF, sF, sN)
            kw["predictor"] = preds[key]
            if spec.get("calib"):
                kw["lap_c"] = calib_factor(preds[key], os.path.join(a.cache, f"calib_{spec['model']}_s{seed}.json"))
        t0 = time.time()
        units, steps = {}, []
        for j in uavs:
            for s in scenes:
                D = [dets[j].get((s, f), np.zeros((0, 11))) for f in range(len(G[s]["tokens"]))]
                frames, st = TK.run(D, tb[s], **kw)
                steps.extend(st["step_s"])
                units[(s, j)] = EF.Unit(EF.prep_unit(frames_for_eval(frames), G[s]), G[s])
        c0, tps, dg, gt = {}, [], 0, 0
        for k, u in units.items():
            c, t, d = u.counts(None, diag=True)
            c0[k] = c
            tps.append(t)
            dg = dg + d
            gt += u.gt_total
        th = EF.thresholds(np.concatenate(tps), gt)
        uniq = sorted(set(x for x in th if not np.isnan(x)))
        cth = {k: {t: u.counts(t)[0] for t in uniq} for k, u in units.items()}
        Ck = {k: np.array([cth[k][t] if not np.isnan(t) else np.zeros(7) for t in th]) for k in units}
        C = sum(Ck.values())
        o = motar_amota(C, th)
        store[conf] = dict(Ck=Ck, c0=c0, th=th)
        allc0 = sum(c0.values())
        g, tp, sw, fp, fn, ds, fr = allc0
        names = ["detected", "coasting", "eval_interp"]
        res["conf"][conf] = {
            "amota_full": o["amota"], "recall_bestmota": o.get("recall"), "ids_bestmota": o.get("ids"),
            "allthr": {"gt": g, "tp": tp, "ids": sw, "fp": fp, "fn": fn, "frag": fr, "mota_all": 1 - (fn + sw + fp) / g,
                       "recall_all": (tp + sw) / g, "motp_all": ds / (tp + sw)},
            "diag": {names[i]: {"n": float(dg[i, 0]), "tp_frac": float(dg[i, 1] / dg[i, 0]) if dg[i, 0] else None,
                                "loc_err_m": float(dg[i, 2] / dg[i, 1]) if dg[i, 1] else None} for i in range(3)},
            "latency_ms": {"mean": 1000 * float(np.mean(steps)), "p95": 1000 * float(np.quantile(steps, .95))},
            "seed_model": seed, "max_miss": mm}
        del units, cth
        print(f"{conf}: AMOTA {o['amota']:.4f} | all-thr IDS {sw:.0f} FP {fp:.0f} FN {fn:.0f} MOTA_all {1 - (fn + sw + fp) / g:.4f}"
              f" | coast n={dg[1, 0]:.0f} tp={dg[1, 1] / max(dg[1, 0], 1):.3f} err={dg[1, 2] / max(dg[1, 1], 1):.3f}"
              f" | {1000 * np.mean(steps):.2f} ms/frame | {time.time() - t0:.0f}s", flush=True)
    # paired scene bootstrap vs W1-0 at the same max_miss (seed irrelevant for W1-0)
    rng = np.random.default_rng(1)
    W = np.array([np.bincount(rng.integers(0, len(scenes), len(scenes)), minlength=len(scenes)) for _ in range(a.nboot)])
    res["boot"] = {"nboot": a.nboot}

    def stats(conf, uset):
        st = store[conf]
        # per scene sums over the UAV set
        Cs = np.array([sum(st["Ck"][(s, j)] for j in uset) for s in scenes])           # (S, 40, 7)
        c0s = np.array([sum(st["c0"][(s, j)] for j in uset) for s in scenes])         # (S, 7)
        return Cs, c0s, st["th"]

    def amota_w(Cs, th, w):
        C = np.tensordot(w, Cs, axes=1)
        return EF.summarize(C, th)[0]["amota"]

    for conf in a.confs:
        arm, mmlab = conf.split("@")[:2]
        base = f"W1-0@{mmlab}"
        if base not in store or base == conf:
            continue
        out = {}
        for uname, uset in [("pooled", uavs)] + [(f"uav{j}", [j]) for j in uavs]:
            Ca, ca, tha = stats(conf, uset)
            Cb, cb, thb = stats(base, uset)
            one = np.ones(len(scenes))
            d_est = amota_w(Ca, tha, one) - amota_w(Cb, thb, one)
            d_b = np.array([amota_w(Ca, tha, w) - amota_w(Cb, thb, w) for w in W])
            e = {"d_amota_fixedthr": [float(d_est), float(np.quantile(d_b, .025)), float(np.quantile(d_b, .975))]}
            if uname == "pooled":
                A, B = W @ ca, W @ cb                                                     # (nboot, 7)
                for nm, f in (("ids", lambda x: x[..., 2]), ("fp", lambda x: x[..., 3]), ("fn", lambda x: x[..., 4]),
                              ("frag", lambda x: x[..., 6]),
                              ("mota_all", lambda x: 1 - (x[..., 4] + x[..., 2] + x[..., 3]) / x[..., 0])):
                    est = float(f(ca.sum(0)) - f(cb.sum(0)))
                    db = f(A) - f(B)
                    e[f"d_{nm}_allthr"] = [est, float(np.quantile(db, .025)), float(np.quantile(db, .975))]
            out[uname] = e
        res["boot"][conf] = out
        p = out["pooled"]
        print(f"BOOT {conf} vs {base}: dAMOTA(fixed thr) {p['d_amota_fixedthr'][0]:+.4f} [{p['d_amota_fixedthr'][1]:+.4f},{p['d_amota_fixedthr'][2]:+.4f}]"
              f" dIDS {p['d_ids_allthr'][0]:+.0f} [{p['d_ids_allthr'][1]:+.0f},{p['d_ids_allthr'][2]:+.0f}]"
              f" dFP {p['d_fp_allthr'][0]:+.0f} dFN {p['d_fn_allthr'][0]:+.0f}"
              f" dMOTA_all {p['d_mota_all_allthr'][0]:+.4f} [{p['d_mota_all_allthr'][1]:+.4f},{p['d_mota_all_allthr'][2]:+.4f}]", flush=True)
    res["wall_s"] = time.time() - t_start
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print(f"done {res['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
