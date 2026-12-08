"""G-W2: downstream tracking with a learned motion predictor, per UAV on UAV3D (val = 30 official val scenes).

Arms (same detections: fine-tuned per-UAV decoders agentft{j}, score >= 0.3; same KF and gates unless stated):
  W1-0d  KF association + KF, output only detected boxes (PubTracker convention; evaluator interpolates gaps)
  W1-0   KF association + KF coasting output (every live confirmed track every frame)   <- baseline
  W1-1   W1-0 but coasting output = GRU prediction from the last detected state
  W1-2   W1-0 but coasting output = OBJ-T prediction
  W1-3   association gate/cost centred on the OBJ-T prediction, KF predicted covariance; KF coasting output
  W1-3L  as W1-3 with the OBJ-T Laplace scale in the gate (S = diag(2 (c b)^2) + r^2 I; c = 1, uncalibrated)
  W1-4   as W1-3L with c calibrated on TRAIN anchors (90 % per-axis coverage at horizons <= 1.5 s)
  W1-5   OBJ-T association (as W1-3) + OBJ-T coasting output
Modes:
  tune  : TRAIN scene subset, max_miss grid per arm, pooled AMOTA (fast evaluator) -> chosen max_miss per arm
  val   : val scenes, each arm at its train-tuned max_miss and at fixed max_miss values; per-UAV and pooled metrics,
          scene-bootstrap CIs of differences vs W1-0, coasting diagnostics, latency; optional nuScenes JSON output
Usage: python -I run_w1.py <mode> <gt.pkl> <det_root> <out.json> [--arms ...] [--max_miss ...] [--tuned tune.json]
       [--write_json DIR --json_arms ...] [--nboot 1000] [--seed_model 0]
"""
import argparse
import collections
import glob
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

W0 = "/home/uservutl/work/swarmwm/w0"
ARMS = {
    "W1-0d": dict(coast="kf", assoc="kf", out_mode="det", model=None),
    "W1-0": dict(coast="kf", assoc="kf", out_mode="full", model=None),
    "W1-1": dict(coast="learned", assoc="kf", out_mode="full", model="gru"),
    "W1-2": dict(coast="learned", assoc="kf", out_mode="full", model="objt"),
    "W1-3": dict(coast="kf", assoc="learned_kf", out_mode="full", model="objt"),
    "W1-3L": dict(coast="kf", assoc="learned_lap", out_mode="full", model="objt"),
    "W1-4": dict(coast="kf", assoc="learned_lap", out_mode="full", model="objt", calib=True),
    "W1-5": dict(coast="learned", assoc="learned_kf", out_mode="full", model="objt"),
}


def norm_consts(cache):
    if os.path.exists(cache):
        d = np.load(cache)
        return d["mF"], d["sF"]
    F = np.load(os.path.join(W0, "tracks_train_m0.npz"))["feats"].astype(np.float32)
    mF, sF = F.mean(0), F.std(0) + 1e-3                      # exactly as train_w0.main
    np.savez(cache, mF=mF, sF=sF)
    return mF, sF


def calib_factor(pred, cache, horizon_max=1.5, n=200000, seed=0):
    """c such that the per-axis Laplace 90 % interval (c b ln 10) covers 90 % of TRAIN residuals at dt <= horizon_max."""
    if os.path.exists(cache):
        return float(json.load(open(cache))["c"])
    d = np.load(os.path.join(W0, "tracks_train_m0.npz"))
    F, NB, T = d["feats"], d["nbrs"], d["tgts"]
    a, k = np.where(np.isfinite(T[:, :, 0]) & (T[:, :, 0] <= horizon_max))
    rng = np.random.default_rng(seed)
    s = rng.choice(len(a), min(n, len(a)), replace=False)
    a, k = a[s], k[s]
    mus, bs = [], []
    for i in range(0, len(a), 8192):
        mu, b = pred(F[a[i:i + 8192]], NB[a[i:i + 8192]], T[a[i:i + 8192], k[i:i + 8192], 0])
        mus.append(mu)
        bs.append(b)
    mu, b = np.concatenate(mus), np.concatenate(bs)
    y = T[a, k, 1:]
    ratio = np.max(np.abs(y - mu) / (b * np.log(10)), axis=1)          # both axes inside <=> ratio <= c
    cov1 = float(np.mean(ratio <= 1.0))
    c = float(np.quantile(ratio, 0.9))
    json.dump({"c": c, "coverage_at_c1": cov1, "n": int(len(a)), "horizon_max_s": horizon_max}, open(cache, "w"), indent=1)
    return c


def load_dets(det_root, j, tok2sf, thr=0.3):
    files = sorted(glob.glob(os.path.join(det_root, f"agentft{j}", "results_nusc.json")) +
                   glob.glob(os.path.join(det_root, "chunk*", f"agentft{j}", "results_nusc.json")))
    by = {}
    for fp in files:
        for tok, boxes in json.load(open(fp))["results"].items():
            if tok not in tok2sf:
                continue
            sc, f = tok2sf[tok]
            rows = [(b["translation"][0], b["translation"][1], b["detection_score"], b["translation"][2], *b["size"],
                     *b["rotation"]) for b in boxes if b["detection_score"] >= thr]
            by[(sc, f)] = np.array(rows, float).reshape(-1, 11)
    return by


def frames_for_eval(frames):
    return [[(o["tid"], o["x"], o["y"], o["score"], 1 if o["coast"] else 0) for o in fr] for fr in frames]


def nusc_boxes(frames, toks, j):
    res = {}
    for f, fr in enumerate(frames):
        res[toks[f]] = [{"sample_token": toks[f], "translation": [o["x"], o["y"], o["z"]], "size": o["size"],
                         "rotation": o["rot"], "velocity": [o["vx"], o["vy"]], "tracking_id": f"{j}_{o['tid']}",
                         "tracking_name": "car", "tracking_score": o["score"]} for o in fr]
    return res


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [float(np.quantile(x, .025)), float(np.quantile(x, .975))] if len(x) else [None, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tune", "val"])
    ap.add_argument("gt"); ap.add_argument("det_root"); ap.add_argument("out")
    ap.add_argument("--timebase", default="/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/data_audit/timebase_trainval.json")
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--max_miss", type=int, nargs="+", default=[1, 2, 3, 4, 6, 8])
    ap.add_argument("--tuned", default=None, help="tune JSON: adds each arm at its chosen max_miss ('tuned')")
    ap.add_argument("--uavs", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--max_scenes", type=int, default=0)
    ap.add_argument("--seed_model", type=int, default=0)
    ap.add_argument("--run_dir", default=os.path.join(W0, "run1"))
    ap.add_argument("--cache", default="/home/uservutl/work/swarmwm/w1")
    ap.add_argument("--write_json", default=None); ap.add_argument("--json_arms", nargs="*", default=[])
    ap.add_argument("--nboot", type=int, default=1000)
    ap.add_argument("--base", default="W1-0")
    a = ap.parse_args()
    t_start = time.time()
    tb = json.load(open(a.timebase))
    G = EF.load_gt(a.gt)
    scenes = sorted(G)
    if a.max_scenes:
        scenes = scenes[:a.max_scenes]
    tok2sf = {t: (s, f) for s in scenes for f, t in enumerate(G[s]["tokens"])}
    mF, sF = norm_consts(os.path.join(a.cache, "norm_train.npz"))
    sN = np.array([20.0, 20.0, 5.0, 5.0, 1.0], np.float32)
    preds = {}

    def get_pred(model):
        if model not in preds:
            preds[model] = TK.Predictor(model, os.path.join(a.run_dir, f"{model}_s{a.seed_model}.pt"), mF, sF, sN, threads=1)
        return preds[model]
    calib = {}
    # configurations: (arm, max_miss label, max_miss value)
    confs = []
    tuned = json.load(open(a.tuned))["chosen"] if a.tuned else {}
    for arm in a.arms:
        for mm in a.max_miss:
            confs.append((arm, f"mm{mm}", mm))
        if arm in tuned:
            confs.append((arm, "tuned", int(tuned[arm])))
    dets = {j: load_dets(a.det_root, j, tok2sf) for j in a.uavs}
    print(f"loaded dets for {len(scenes)} scenes x {len(a.uavs)} UAVs ({time.time() - t_start:.0f}s)", flush=True)
    evals, lat, ntr = {}, {}, {}
    done_runs = {}
    for arm, lab, mm in confs:
        key = f"{arm}@{lab}"
        if (arm, mm) in done_runs:                            # 'tuned' equal to a fixed value: reuse
            src = done_runs[(arm, mm)]
            evals[key], lat[key], ntr[key] = evals[src], lat[src], ntr[src]
            if a.write_json and arm in a.json_arms:
                import shutil
                for j in a.uavs:
                    shutil.copy(os.path.join(a.write_json, f"{src.replace('@', '_')}_uav{j}.json"),
                                os.path.join(a.write_json, f"{arm}_{lab}_uav{j}.json"))
            continue
        spec = ARMS[arm]
        kw = dict(coast=spec["coast"], assoc=spec["assoc"], out_mode=spec["out_mode"], max_miss=mm)
        if spec["model"]:
            kw["predictor"] = get_pred(spec["model"])
            if spec.get("calib"):
                if spec["model"] not in calib:
                    calib[spec["model"]] = calib_factor(kw["predictor"], os.path.join(a.cache, f"calib_{spec['model']}_s{a.seed_model}.json"))
                kw["lap_c"] = calib[spec["model"]]
        ev = EF.ArmEval()
        steps, nt = [], 0
        t0 = time.time()
        jout = {j: {} for j in a.uavs} if (a.write_json and arm in a.json_arms) else None
        for j in a.uavs:
            for s in scenes:
                T = tb[s]
                D = [dets[j].get((s, f), np.zeros((0, 11))) for f in range(len(G[s]["tokens"]))]
                frames, st = TK.run(D, T, **kw)
                steps.extend(st["step_s"])
                nt += st["n_tracks"]
                if a.mode == "val":
                    ev.add((s, j), frames_for_eval(frames), G[s])
                else:
                    u = EF.Unit(EF.prep_unit(frames_for_eval(frames), G[s]), G[s])
                    ev.units[(s, j)] = u
                if jout is not None:
                    jout[j].update(nusc_boxes(frames, G[s]["tokens"], j))
        if jout is not None:
            os.makedirs(a.write_json, exist_ok=True)
            for j in a.uavs:
                json.dump({"results": jout[j], "meta": {"use_camera": True, "use_lidar": False, "use_radar": False,
                                                        "use_map": False, "use_external": False}},
                          open(os.path.join(a.write_json, f"{arm}_{lab}_uav{j}.json"), "w"))
        evals[key] = ev
        lat[key] = {"mean_ms_per_frame": 1000 * float(np.mean(steps)), "p95_ms": 1000 * float(np.quantile(steps, .95)),
                    "max_ms": 1000 * float(np.max(steps))}
        ntr[key] = nt
        done_runs[(arm, mm)] = key
        print(f"{key}: ran+eval-prep {time.time() - t0:.0f}s, {lat[key]['mean_ms_per_frame']:.2f} ms/frame", flush=True)

    res = {"mode": a.mode, "scenes": scenes, "uavs": a.uavs, "seed_model": a.seed_model, "calib": calib,
           "latency": lat, "n_tracks": ntr, "conf": {}}
    if a.mode == "tune":
        for key, ev in evals.items():
            # pooled AMOTA over all (scene, UAV) accumulators, computed directly (no step tables)
            units = ev.units
            tps, gt = [], 0
            c0 = {}
            for k, u in units.items():
                c, t, _ = u.counts(None)
                tps.append(t)
                gt += u.gt_total
            th = EF.thresholds(np.concatenate(tps), gt)
            C = np.zeros((EF.NTHR, 7))
            cache = {}
            for kk in range(EF.NTHR):
                if np.isnan(th[kk]):
                    continue
                if th[kk] not in cache:
                    cache[th[kk]] = sum(u.counts(th[kk])[0] for u in units.values())
                C[kk] = cache[th[kk]]
            o, _ = EF.summarize(C, th)
            res["conf"][key] = o
            print(f"TUNE {key}: " + " ".join(f"{k}={o.get(k, float('nan')):.4f}" for k in ("amota", "amotp", "recall", "ids", "frag", "mota")), flush=True)
        chosen = {}
        for arm in a.arms:
            best = max(a.max_miss, key=lambda mm: (res["conf"][f"{arm}@mm{mm}"]["amota"], -mm))
            chosen[arm] = best
        res["chosen"] = chosen
        print("CHOSEN", json.dumps(chosen), flush=True)
    else:
        allkeys = [(s, j) for s in scenes for j in a.uavs]
        for key, ev in evals.items():
            r = {"pooled": ev.pooled(allkeys)[0], "per_uav": {}, "diag_pooled": ev.diag(allkeys)}
            for j in a.uavs:
                r["per_uav"][str(j)] = ev.pooled([(s, j) for s in scenes])[0]
            res["conf"][key] = r
            p = r["pooled"]
            print(f"VAL {key}: " + " ".join(f"{k}={p.get(k, float('nan')):.4f}" for k in ("amota", "amotp", "recall", "ids", "frag", "mota", "motp")), flush=True)
        # scene bootstrap (pooled over UAVs and per UAV), paired differences vs the base arm at the same max_miss label
        t0 = time.time()
        B = EF.boot_pooled(evals, scenes, a.uavs, nboot=a.nboot, seed=0)
        Bu = {j: EF.boot_pooled(evals, scenes, [j], nboot=a.nboot, seed=0) for j in a.uavs}
        res["boot"] = {"nboot": a.nboot, "pooled": {}, "per_uav": {}}
        for key in evals:
            arm, lab = key.split("@")
            bkey = f"{a.base}@{lab}"
            ent = {k: ci(B[key][k]) for k in ("amota", "recall", "ids", "amotp")}
            if bkey in evals and bkey != key:
                for k in ("amota", "amotp", "recall", "ids", "frag", "mota", "motp"):
                    est = res["conf"][key]["pooled"].get(k, np.nan) - res["conf"][bkey]["pooled"].get(k, np.nan)
                    ent[f"d_{k}"] = [float(est)] + ci(B[key][k] - B[bkey][k])
            res["boot"]["pooled"][key] = ent
            res["boot"]["per_uav"][key] = {}
            for j in a.uavs:
                e2 = {"amota_ci": ci(Bu[j][key]["amota"])}
                if bkey in evals and bkey != key:
                    est = res["conf"][key]["per_uav"][str(j)]["amota"] - res["conf"][bkey]["per_uav"][str(j)]["amota"]
                    e2["d_amota"] = [float(est)] + ci(Bu[j][key]["amota"] - Bu[j][bkey]["amota"])
                res["boot"]["per_uav"][key][str(j)] = e2
        print(f"bootstrap {a.nboot}: {time.time() - t0:.0f}s", flush=True)
        for key, e in res["boot"]["pooled"].items():
            if "d_amota" in e:
                print(f"BOOT {key} vs {a.base}: dAMOTA {e['d_amota'][0]:+.4f} [{e['d_amota'][1]:+.4f},{e['d_amota'][2]:+.4f}]"
                      f" dRecall {e['d_recall'][0]:+.4f} [{e['d_recall'][1]:+.4f},{e['d_recall'][2]:+.4f}]"
                      f" dIDS {e['d_ids'][0]:+.0f} [{e['d_ids'][1]:+.0f},{e['d_ids'][2]:+.0f}]", flush=True)
    res["wall_s"] = time.time() - t_start
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print(f"done {res['wall_s']:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
