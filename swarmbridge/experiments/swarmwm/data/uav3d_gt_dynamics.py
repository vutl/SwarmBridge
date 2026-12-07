"""R6 / H-A3 diagnostic: how predictable are UAV3D ground-truth object trajectories with physical baselines?

Stage 1 (extract): stream sample_annotation.json (pretty-printed, one field per line) and write per split an npz with
(scene index, instance index, frame, x, y, vx, vy) for the manifest scenes. The npz is derived per-object data:
kept OUT of git (written under ~/work/swarmwm).
Stage 2 (analyse): for every object window with enough context, predict the position h frames ahead (h = 1..15,
0.2 s per frame) with hold-last, constant velocity from finite differences (CV-fd), constant velocity from the
annotated velocity (CV-gt), and constant acceleration (CA-fd); report error quantiles per h, plus motion statistics
(speed, stationary share, heading change). Aggregate statistics only are written to the repo.

NOTE (08/12): the horizon labels here assume DT = 0.2 s per frame, which is WRONG for UAV3D (irregular 0.1-1.55 s steps).
The horizons in gt_dynamics.json are therefore in FRAMES; uav3d_timebase.py redoes the analysis in seconds. This
script is kept for its extraction stage.

Usage: python -I uav3d_gt_dynamics.py <v1.0 root> <manifest.json> <npz dir> <out summary.json>
"""
import collections
import json
import math
import os
import re
import sys

import numpy as np

DT = 0.2
H = list(range(1, 16))
RX = re.compile(r'^\s*"(sample_token|instance_token|vx|vy)":\s*"?([^",]*)"?,?\s*$')


def extract(root, man, npz_dir):
    split_of = {s: sp for sp in ("train", "val") for s in man[sp]}          # test scenes are not touched
    scenes = json.load(open(f"{root}/v1.0-trainval/scene.json"))
    samples = {s["token"]: s for s in json.load(open(f"{root}/v1.0-trainval/sample.json"))}
    frame = {}
    for sc in scenes:
        if sc["name"] not in split_of:
            continue
        t, i = sc["first_sample_token"], 0
        while t:
            frame[t] = (sc["name"], i)
            t, i = samples[t]["next"], i + 1
    rows = collections.defaultdict(list)
    inst_id = {}
    cur, tr_left, tr = {}, 0, []
    with open(f"{root}/v1.0-trainval/sample_annotation.json") as f:
        for line in f:
            if tr_left:
                tr.append(float(line.strip().rstrip(",")))
                tr_left -= 1
                if not tr_left:
                    cur["xyz"] = tr
                continue
            if '"translation": [' in line:
                tr_left, tr = 3, []
                continue
            m = RX.match(line)
            if not m:
                continue
            cur[m.group(1)] = m.group(2)
            if m.group(1) == "vy":                       # vy follows vx, translation, tokens in every record
                fr = frame.get(cur.get("sample_token"))
                if fr is not None:
                    sc, fi = fr
                    key = (sc, cur["instance_token"])
                    if key not in inst_id:
                        inst_id[key] = len(inst_id)
                    rows[split_of[sc]].append((int(sc.split("_")[1]), inst_id[key], fi, cur["xyz"][0], cur["xyz"][1],
                                               float(cur["vx"]), float(cur["vy"])))
                cur = {}
    os.makedirs(npz_dir, exist_ok=True)
    for sp, r in rows.items():
        a = np.array(r, float)
        np.savez_compressed(f"{npz_dir}/gt_tracks_{sp}.npz", a=a)
        print(sp, a.shape, flush=True)


def q(x):
    x = np.asarray(x)
    return {"n": int(x.size), "mean": round(float(x.mean()), 3), "p50": round(float(np.median(x)), 3),
            "p90": round(float(np.quantile(x, 0.9)), 3), "p99": round(float(np.quantile(x, 0.99)), 3)}


def analyse(npz_dir, sp):
    a = np.load(f"{npz_dir}/gt_tracks_{sp}.npz")["a"]
    tracks = collections.defaultdict(dict)
    for sc, ins, fi, x, y, vx, vy in a:
        tracks[int(ins)][int(fi)] = (x, y, vx, vy)
    err = {m: {h: [] for h in H} for m in ("hold", "cv_fd", "cv_gt", "ca_fd")}
    speed, dhead = [], []
    per_scene_cv5 = collections.defaultdict(list)
    for ins, tr in tracks.items():
        fs = sorted(tr)
        P = {f: np.array(tr[f][:2]) for f in fs}
        V = {f: np.array(tr[f][2:]) for f in fs}
        for f in fs:
            speed.append(float(np.linalg.norm(V[f])))
            if f - 1 in P and f + 1 in P:
                d1, d2 = P[f] - P[f - 1], P[f + 1] - P[f]
                if np.linalg.norm(d1) > 0.2 and np.linalg.norm(d2) > 0.2:   # moving >= 1 m/s
                    ang = math.atan2(d2[1], d2[0]) - math.atan2(d1[1], d1[0])
                    dhead.append(abs((ang + math.pi) % (2 * math.pi) - math.pi) / DT)
        for t in fs:
            if t - 2 not in P:
                continue
            v_fd = (P[t] - P[t - 1]) / DT
            a_fd = (P[t] - 2 * P[t - 1] + P[t - 2]) / DT ** 2
            for h in H:
                if t + h not in P:
                    continue
                tgt, dt = P[t + h], h * DT
                err["hold"][h].append(np.linalg.norm(P[t] - tgt))
                err["cv_fd"][h].append(np.linalg.norm(P[t] + v_fd * dt - tgt))
                err["cv_gt"][h].append(np.linalg.norm(P[t] + V[t] * dt - tgt))
                err["ca_fd"][h].append(np.linalg.norm(P[t] + v_fd * dt + 0.5 * a_fd * dt ** 2 - tgt))
    speed = np.array(speed)
    out = {"objects": len(tracks), "speed_mps": q(speed), "stationary_share(<0.5m/s)": round(float((speed < 0.5).mean()), 3),
           "heading_rate_radps(moving)": q(dhead) if dhead else None,
           "pos_error_m": {m: {f"h{h}({h * DT:.1f}s)": q(e[h]) for h in H if e[h]} for m, e in err.items()}}
    return out


def main(root, man_path, npz_dir, out_path):
    man = json.load(open(man_path))
    if not all(os.path.exists(f"{npz_dir}/gt_tracks_{sp}.npz") for sp in ("train", "val")):
        extract(root, man, npz_dir)
    res = {sp: analyse(npz_dir, sp) for sp in ("train", "val")}        # test not analysed (locked)
    json.dump(res, open(out_path, "w"), indent=1)
    for sp, r in res.items():
        print(sp, "objects", r["objects"], "speed", r["speed_mps"], "stationary", r["stationary_share(<0.5m/s)"])
        print("  heading rate", r["heading_rate_radps(moving)"])
        for m, d in r["pos_error_m"].items():
            print(" ", m, {k: (v["p50"], v["p90"], v["p99"]) for k, v in d.items() if k.split("(")[0] in ("h1", "h3", "h5", "h10", "h15")})


if __name__ == "__main__":
    main(*sys.argv[1:5])
