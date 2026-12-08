"""G-W2 official-evaluator side (legacy env: python 3.8, UAV3D nuscenes devkit + projects/ from ~/work/uav3d_track).

Run from ~/work/uav3d_track with ~/envs/uav3d/bin/python. Sub-commands:
  export <split> <scenes.txt> <out.pkl>
      GT tracks exactly as the official UAV3D TrackingEval sees them (load_gt -> add_center_dist ->
      filter_eval_boxes -> create_tracks, incl. its interpolation), plus per-sample UAV0 camera xy (the ego point of
      the eval range filter) and sample timestamps. Used by the fast evaluator (evalfast.py).
  eval <scenes.txt> <out_dir> NAME=RESULTS_JSON ...
      official TrackingEval (tracking_nips_2019, the UAV3D-modified loaders) per file, restricted to the scenes.
  pooled <scenes.txt> <out.json> NAME=J0,J1,J2,J3,J4 ...
      official TrackingEvaluation (projects.algo) on the pooled per-UAV tracks: every (scene, UAV) is its own
      accumulator ("scene" key = scene_token|uav), so per-UAV GT copies are independent units; same aggregation as
      TrackingEval.evaluate.
  pub <scenes.txt> <timebase.json> <thr> <out_dir> NAME=DET_JSON ...
      the official CenterPoint PubTracker pattern of uav3d_comm/track_run.py (max_age 3, greedy), but with
      dt = reconstructed time step (timebase) and detections thresholded at thr; writes NAME/tracking_result.json.
The split lists of projects/splits.py are overridden in memory ('val' / 'train' = the given scenes); nothing on disk
is modified. The UAV3D test split is never loaded (v1.0-trainval only).
"""
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.getcwd())
ROOT = os.environ.get("UAV3D_ROOT", "/home/uservutl/data/uav3d/v1.0")
VERSION = "v1.0-trainval"


def read_scenes(p):
    return [s.strip() for s in open(p) if s.strip()]


def patch_splits(split, scenes):
    import projects.splits as S
    orig = S.create_splits_scenes

    def css(verbose=False):
        d = dict(orig(verbose))
        d[split] = list(scenes)
        return d
    S.create_splits_scenes = css
    for mod in ("projects.common.loaders", "projects.tracking.loaders", "projects.evaluate", "projects.utils",
                "projects.algo"):
        try:
            m = __import__(mod, fromlist=["x"])
            if hasattr(m, "create_splits_scenes"):
                m.create_splits_scenes = css
        except ImportError:
            pass


def get_nusc():
    from nuscenes import NuScenes
    t0 = time.time()
    nusc = NuScenes(version=VERSION, dataroot=ROOT, verbose=False)
    print(f"nusc loaded {time.time() - t0:.0f}s", flush=True)
    import projects.evaluate as PE
    PE.NuScenes = lambda *a, **k: nusc            # TrackingEval reloads the DB per file otherwise (same version/root)
    return nusc


def cam0_xy(nusc, tok):
    s = nusc.get("sample", tok)
    sd = nusc.get("sample_data", s["data"]["CAMERA_BOTTOM_id_0"])
    t = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])["translation"]
    return [float(t[0]), float(t[1])]


def gt_tracks(nusc, split):
    from nuscenes.eval.common.config import config_factory
    from nuscenes.eval.tracking.data_classes import TrackingBox
    from projects.common.loaders import load_gt, add_center_dist, filter_eval_boxes
    from projects.tracking.loaders import create_tracks
    cfg = config_factory("tracking_nips_2019")
    gt = load_gt(nusc, split, TrackingBox, verbose=False)
    gt = add_center_dist(nusc, gt)
    gt = filter_eval_boxes(nusc, gt, cfg.class_range, verbose=False)
    return create_tracks(gt, nusc, split, gt=True), cfg


def cmd_export(split, scenes_file, out):
    scenes = read_scenes(scenes_file)
    patch_splits(split, scenes)
    nusc = get_nusc()
    tracks, cfg = gt_tracks(nusc, split)
    res = {"split": split, "scenes": {}}
    for sc in nusc.scene:
        if sc["name"] not in scenes:
            continue
        tr = tracks[sc["token"]]
        toks, tok = [], sc["first_sample_token"]
        while tok:
            toks.append(tok)
            tok = nusc.get("sample", tok)["next"]
        ts = [nusc.get("sample", t)["timestamp"] for t in toks]
        assert list(tr.keys()) == ts, sc["name"]
        frames = []
        for t in ts:
            boxes = [b for b in tr[t] if b.tracking_name == "car"]
            frames.append(([b.tracking_id for b in boxes], [[float(b.translation[0]), float(b.translation[1])] for b in boxes]))
        res["scenes"][sc["name"]] = {"token": sc["token"], "tokens": toks, "timestamps": ts, "gt": frames,
                                     "cam0": [cam0_xy(nusc, t) for t in toks]}
    pickle.dump(res, open(out, "wb"), protocol=4)
    n = sum(len(f[0]) for s in res["scenes"].values() for f in s["gt"])
    print(f"exported {len(res['scenes'])} scenes, {n} GT boxes -> {out}", flush=True)


def summarize(md, cfg):
    """TrackingEval.evaluate step 2 for the class 'car' (copied logic)."""
    import numpy as np
    from nuscenes.eval.tracking.constants import AVG_METRIC_MAP, MOT_METRIC_MAP
    from nuscenes.eval.tracking.data_classes import TrackingMetricData
    out = {}
    if np.all(np.isnan(md.mota)):
        bi = None
    else:
        bi = int(np.nanargmax(md.mota))
    if bi is not None:
        for name in MOT_METRIC_MAP.values():
            if name:
                out[name] = float(md.get_metric(name)[bi])
    for name in AVG_METRIC_MAP:
        v = np.array(md.get_metric(AVG_METRIC_MAP[name]), dtype=float)
        assert len(v) == TrackingMetricData.nelem
        if np.all(np.isnan(v)):
            out[name] = float("nan")
        else:
            v[np.isnan(v)] = cfg.metric_worst[name]
            out[name] = float(np.nanmean(v))
    out["best_thr_idx"] = bi
    out["per_thr"] = {k: [float(x) for x in md.get_metric(k)] for k in ("motar", "mota", "motp", "recall", "tp", "fp",
                                                                       "fn", "ids", "frag", "gt")}
    out["confidence"] = [float(x) for x in md.confidence]
    return out


def restrict(path, tokens, tmpdir, name):
    res = json.load(open(path))
    miss = tokens - set(res["results"])
    if miss:
        raise SystemExit(f"{path}: {len(miss)} sample tokens missing")
    res["results"] = {t: v for t, v in res["results"].items() if t in tokens}
    p = os.path.join(tmpdir, f"{name}.json")
    json.dump(res, open(p, "w"))
    return p


def cmd_eval(scenes_file, out_dir, specs):
    from nuscenes.eval.common.config import config_factory
    from projects.evaluate import TrackingEval
    scenes = read_scenes(scenes_file)
    patch_splits("val", scenes)
    nusc = get_nusc()
    tokens = {s["token"] for s in nusc.sample if nusc.get("scene", s["scene_token"])["name"] in scenes}
    os.makedirs(out_dir, exist_ok=True)
    allres = {}
    for spec in specs:
        name, path = spec.split("=", 1)
        d = os.path.join(out_dir, name)
        os.makedirs(d, exist_ok=True)
        p = restrict(path, tokens, d, "input_restricted")
        t0 = time.time()
        ev = TrackingEval(config=config_factory("tracking_nips_2019"), result_path=p, eval_set="val", output_dir=d,
                          nusc_version=VERSION, nusc_dataroot=ROOT, verbose=False)
        ev.main(render_curves=False)
        os.remove(p)
        s = json.load(open(os.path.join(d, "metrics_summary.json")))
        keep = {k: s.get(k) for k in ("amota", "amotp", "mota", "motp", "recall", "ids", "frag", "tp", "fp", "fn", "gt",
                                      "mt", "ml", "faf", "tid", "lgd")}
        keep["eval_s"] = time.time() - t0
        allres[name] = keep
        print("OFFICIAL", name, json.dumps(keep), flush=True)
    json.dump(allres, open(os.path.join(out_dir, "official_summary.json"), "w"), indent=1)


def cmd_pooled(scenes_file, out, specs):
    import numpy as np
    from nuscenes.eval.common.config import config_factory
    from nuscenes.eval.tracking.data_classes import TrackingBox, TrackingMetricData
    from projects.common.loaders import load_prediction, add_center_dist, filter_eval_boxes
    from projects.tracking.loaders import create_tracks
    from projects.algo import TrackingEvaluation
    scenes = read_scenes(scenes_file)
    patch_splits("val", scenes)
    nusc = get_nusc()
    tokens = {s["token"] for s in nusc.sample if nusc.get("scene", s["scene_token"])["name"] in scenes}
    gtt, cfg = gt_tracks(nusc, "val")
    allres = {}
    tmp = os.path.dirname(os.path.abspath(out))
    for spec in specs:
        name, paths = spec.split("=", 1)
        G, P = {}, {}
        t0 = time.time()
        for j, path in enumerate(paths.split(",")):
            p = restrict(path, tokens, tmp, f"_pooled_tmp_{j}")
            pb, _ = load_prediction(p, cfg.max_boxes_per_sample, TrackingBox, verbose=False)
            os.remove(p)
            pb = add_center_dist(nusc, pb)
            pb = filter_eval_boxes(nusc, pb, cfg.class_range, verbose=False)
            pt = create_tracks(pb, nusc, "val", gt=False)
            for sc in gtt:
                G[f"{sc}|{j}"] = gtt[sc]
                P[f"{sc}|{j}"] = pt[sc]
        ev = TrackingEvaluation(G, P, "car", cfg.dist_fcn_callable, cfg.dist_th_tp, cfg.min_recall,
                                num_thresholds=TrackingMetricData.nelem, metric_worst=cfg.metric_worst, verbose=False)
        md = ev.accumulate()
        s = summarize(md, cfg)
        s["eval_s"] = time.time() - t0
        allres[name] = s
        print("POOLED", name, json.dumps({k: v for k, v in s.items() if k not in ("per_thr", "confidence")}), flush=True)
    json.dump(allres, open(out, "w"), indent=1)


def cmd_pub(scenes_file, timebase, thr, out_dir, specs):
    from pub_tracker import PubTracker
    scenes = read_scenes(scenes_file)
    nusc = get_nusc()
    tb = json.load(open(timebase))
    frames = []
    for sc in nusc.scene:
        if sc["name"] not in scenes:
            continue
        tok, i = sc["first_sample_token"], 0
        while tok:
            frames.append({"token": tok, "first": i == 0, "dt": 0.0 if i == 0 else tb[sc["name"]][i] - tb[sc["name"]][i - 1]})
            tok, i = nusc.get("sample", tok)["next"], i + 1
    for spec in specs:
        name, path = spec.split("=", 1)
        preds = json.load(open(path))["results"]
        tracker = PubTracker(max_age=3, hungarian=False)
        res = {"results": {}, "meta": {"use_camera": True, "use_lidar": False, "use_radar": False, "use_map": False,
                                       "use_external": False}}
        t0 = time.time()
        for f in frames:
            if f["first"]:
                tracker.reset()
            dets = [dict(d) for d in preds.get(f["token"], []) if d["detection_score"] >= thr]
            out = tracker.step_centertrack(dets, f["dt"])
            res["results"][f["token"]] = [{
                "sample_token": f["token"], "translation": o["translation"], "size": o["size"], "rotation": o["rotation"],
                "velocity": o["velocity"], "tracking_id": str(o["tracking_id"]), "tracking_name": o["detection_name"],
                "tracking_score": o["detection_score"]} for o in out if o["active"] != 0]
        d = os.path.join(out_dir, name)
        os.makedirs(d, exist_ok=True)
        json.dump(res, open(os.path.join(d, "tracking_result.json"), "w"))
        print(f"PUB {name}: {len(frames)} frames, {1000 * (time.time() - t0) / len(frames):.2f} ms/frame", flush=True)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "export":
        cmd_export(sys.argv[2], sys.argv[3], sys.argv[4])
    elif c == "eval":
        cmd_eval(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif c == "pooled":
        cmd_pooled(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif c == "pub":
        cmd_pub(sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5], sys.argv[6:])
    else:
        raise SystemExit(c)
