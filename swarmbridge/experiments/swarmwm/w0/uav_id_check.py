"""Direct check of the UAV identity mapping used by the geometry prior (receiver-belief.md, 'Identity mapping and
telemetry'): harness agent j (detections det_root/*/agentft{j}) <-> UAV3D v1.0 CAMERA_BOTTOM_id_i pose (rxbelief
build_poses, uav_xyz.json). For every detection of agent j at frame f, the horizontal distance to each UAV i's
bottom-camera position at f; confusion matrix counts[j][argmin_i]; median distance to UAV j versus to the nearest
other UAV; per-frame UAV horizontal displacement (pose-latency sensitivity). Metadata and detector outputs only;
writes aggregates only.
usage: python -I uav_id_check.py <det_root> <timebase.json> <v1.0 root> <uav_xyz.json> <out.json> [--thr 0.3]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tracks import load_dets  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for k in ("det_root", "timebase", "v1root", "poses", "out"):
        ap.add_argument(k)
    ap.add_argument("--thr", type=float, default=0.3)
    a = ap.parse_args()
    tb = json.load(open(a.timebase))
    scenes = json.load(open(f"{a.v1root}/v1.0-trainval/scene.json"))
    samples = {s["token"]: s for s in json.load(open(f"{a.v1root}/v1.0-trainval/sample.json"))}
    tok2sf = {}
    for sc in scenes:
        if sc["name"] not in tb:
            continue
        t, k = sc["first_sample_token"], 0
        while t:
            tok2sf[t] = (sc["name"], k)
            t, k = samples[t]["next"], k + 1
    poses = json.load(open(a.poses))
    D = [load_dets(a.det_root, j, a.thr, tok2sf) for j in range(5)]
    names = sorted(set().union(*[set(d) for d in D]) & set(poses))
    cm = np.zeros((5, 5), np.int64)
    d_own, d_oth, rank = [], [], []
    per_scene_diag = []
    step, alt = [], []
    R_M = 2.0
    cu = np.zeros((5, 5), np.int64)       # unique dets of agent j x nearest UAV
    cmiss = np.zeros((5, 5), np.int64)    # dets missed only by agent j x farthest UAV
    for n in names:
        P = poses[n]
        c_s = np.zeros((5, 5), np.int64)
        for f in range(len(P)):
            if any(v is None for v in P[f]):
                continue
            U = np.array(P[f], float)
            alt += list(U[:, 2])
            if f + 1 < len(P) and all(v is not None for v in P[f + 1]):
                step += list(np.linalg.norm(np.array(P[f + 1], float)[:, :2] - U[:, :2], axis=1))
            for j in range(5):
                if f >= len(D[j][n]):
                    continue
                X = D[j][n][f]
                if len(X) == 0:
                    continue
                d = np.linalg.norm(X[:, None, :2] - U[None, :, :2], axis=2)        # (n_det, 5)
                am = d.argmin(1)
                np.add.at(c_s[j], am, 1)
                d_own += list(d[:, j])
                d_oth += list(np.delete(d, j, axis=1).min(1))
                rank += list((d < d[:, [j]]).sum(1))                            # 0 = own UAV nearest
            # edge tests: footprints (~+-80 m) are much larger than the UAV spacing (~20 m), so identity shows only
            # at the footprint edges. unique: dets of j with no det of any other agent within R_M; missed: dets seen
            # by >= 3 of the other 4 agents (cluster = det of the lowest-index such agent) with no det of j within R_M
            Xs = [D[j][n][f][:, :2] if f < len(D[j][n]) else np.zeros((0, 2)) for j in range(5)]
            for j in range(5):
                for x in Xs[j]:
                    if all(len(Xs[k]) == 0 or np.min(np.linalg.norm(Xs[k] - x, axis=1)) > R_M for k in range(5) if k != j):
                        cu[j, int(np.argmin(np.linalg.norm(U[:, :2] - x, axis=1)))] += 1
            for k0 in range(5):
                for x in Xs[k0]:
                    seen = [k for k in range(5) if len(Xs[k]) and np.min(np.linalg.norm(Xs[k] - x, axis=1)) <= R_M]
                    if min(seen) != k0:
                        continue                                                # count each cluster once
                    miss = [j for j in range(5) if j not in seen]
                    if len(miss) == 1 and len(seen) >= 3:
                        cmiss[miss[0], int(np.argmax(np.linalg.norm(U[:, :2] - x, axis=1)))] += 1
        cm += c_s
        tot = c_s.sum()
        if tot:
            per_scene_diag.append(float(np.trace(c_s) / tot))
    d_own, d_oth, rank = np.array(d_own), np.array(d_oth), np.array(rank)
    out = dict(scenes=len(names), detections=int(cm.sum()), thr=a.thr, confusion_agent_by_nearest_uav=cm.tolist(),
               diag_frac=float(np.trace(cm) / max(cm.sum(), 1)),
               row_diag_frac=[float(cm[j, j] / max(cm[j].sum(), 1)) for j in range(5)],
               per_scene_diag_frac=dict(min=float(np.min(per_scene_diag)), p05=float(np.quantile(per_scene_diag, .05)),
                                        median=float(np.median(per_scene_diag))),
               dist_own_m=dict(median=float(np.median(d_own)), p90=float(np.quantile(d_own, .9))),
               dist_nearest_other_m=dict(median=float(np.median(d_oth)), p10=float(np.quantile(d_oth, .1))),
               own_rank_hist=np.bincount(rank, minlength=5).tolist(),
               uav_step_per_frame_m=dict(median=float(np.median(step)), p90=float(np.quantile(step, .9)),
                                         max=float(np.max(step))),
               uav_alt_m=dict(median=float(np.median(alt)), min=float(np.min(alt)), max=float(np.max(alt))),
               match_radius_m=R_M,
               confusion_unique_by_nearest_uav=cu.tolist(),
               unique_diag_frac=float(np.trace(cu) / max(cu.sum(), 1)),
               unique_row_diag_frac=[float(cu[j, j] / max(cu[j].sum(), 1)) for j in range(5)],
               confusion_missed_by_farthest_uav=cmiss.tolist(),
               missed_diag_frac=float(np.trace(cmiss) / max(cmiss.sum(), 1)),
               missed_row_diag_frac=[float(cmiss[j, j] / max(cmiss[j].sum(), 1)) for j in range(5)])
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
