"""R6 finding: UAV3D frames are NOT 0.2 s apart. The sample timestamps are renderer wall-clock (~2.7 s apart), and the
simulated time step between consecutive annotated frames varies. It is recovered exactly from the annotations: for
steady movers, displacement / mean annotated speed is identical for every object in a frame pair (within-pair IQR 0)
and quantised at 0.05 s (20 Hz CARLA tick).

This script (1) reconstructs a simulated-time axis per scene (dt per frame pair = median over steady movers, rounded
to 0.05 s), (2) re-runs the physical-baseline predictability check with horizons in SECONDS.
Input: the gt_tracks_<split>.npz from uav3d_gt_dynamics.py (scene, instance, frame, x, y, vx, vy).
Usage: python -I uav3d_timebase.py <npz dir> <out timebase.json> <out predictability.json>
"""
import collections
import json
import sys

import numpy as np

HS = (0.5, 1.0, 2.0, 3.0, 5.0)        # horizon bins (s): nearest reachable future frame within +-25 %


def timebase(a):
    order = np.lexsort((a[:, 2], a[:, 1]))
    a = a[order]
    same = (a[1:, 1] == a[:-1, 1]) & (a[1:, 2] == a[:-1, 2] + 1)
    disp = np.linalg.norm(a[1:, 3:5] - a[:-1, 3:5], axis=1)
    v0, v1 = np.linalg.norm(a[:-1, 5:7], axis=1), np.linalg.norm(a[1:, 5:7], axis=1)
    m = same & (v0 > 3) & (v1 > 3) & (np.abs(v1 - v0) < 0.5)
    g = collections.defaultdict(list)
    for s, f, x in zip(a[:-1, 0][m], a[:-1, 2][m], disp[m] / (0.5 * (v0[m] + v1[m]))):
        g[(int(s), int(f))].append(x)
    tb, qual = {}, []
    for s in sorted({int(x) for x in a[:, 0]}):
        nf = int(a[a[:, 0] == s, 2].max()) + 1
        t = [0.0]
        for f in range(nf - 1):
            v = g.get((s, f))
            if not v or len(v) < 3:
                raise SystemExit(f"scene {s} pair {f}: too few steady movers")
            d = float(np.median(v))
            qual.append(abs(d - round(d / 0.05) * 0.05))
            t.append(t[-1] + round(d / 0.05) * 0.05)
        tb[f"scene_{s:04d}"] = [round(x, 3) for x in t]
    return tb, float(np.quantile(qual, 0.99))


def predictability(a, tb):
    tracks = collections.defaultdict(dict)
    for s, ins, f, x, y, vx, vy in a:
        tracks[(int(s), int(ins))][int(f)] = np.array([x, y])
    err = {m: {h: [] for h in HS} for m in ("hold", "cv_fd", "ca_fd")}
    for (s, _), tr in tracks.items():
        T = tb[f"scene_{s:04d}"]
        fs = sorted(tr)
        for t in fs:
            if t - 2 not in tr:
                continue
            d1, d2 = T[t] - T[t - 1], T[t - 1] - T[t - 2]
            v = (tr[t] - tr[t - 1]) / d1
            vp = (tr[t - 1] - tr[t - 2]) / d2
            acc = (v - vp) / (0.5 * (d1 + d2))
            for h in HS:
                cand = [f for f in fs if f > t and abs((T[f] - T[t]) - h) <= 0.25 * h]
                if not cand:
                    continue
                f = min(cand, key=lambda f: abs((T[f] - T[t]) - h))
                dt = T[f] - T[t]
                err["hold"][h].append(np.linalg.norm(tr[t] - tr[f]))
                err["cv_fd"][h].append(np.linalg.norm(tr[t] + v * dt - tr[f]))
                err["ca_fd"][h].append(np.linalg.norm(tr[t] + v * dt + 0.5 * acc * dt ** 2 - tr[f]))

    def q(x):
        x = np.asarray(x)
        return {"n": int(x.size), "mean": round(float(x.mean()), 3), "p50": round(float(np.median(x)), 3),
                "p90": round(float(np.quantile(x, .9)), 3), "p99": round(float(np.quantile(x, .99)), 3)}
    return {m: {f"{h}s": q(e[h]) for h in HS if e[h]} for m, e in err.items()}


def main(npz_dir, out_tb, out_pred):
    tbs, res = {}, {}
    for sp in ("train", "val"):
        a = np.load(f"{npz_dir}/gt_tracks_{sp}.npz")["a"]
        tb, q99 = timebase(a)
        tbs.update(tb)
        dts = np.concatenate([np.diff(t) for t in tb.values()])
        dur = np.array([t[-1] for t in tb.values()])
        res[sp] = {"scenes": len(tb), "rounding_residual_p99_s": round(q99, 4),
                   "dt_s_hist": {f"{k:.2f}": int(v) for k, v in zip(*np.unique(dts.round(2), return_counts=True))},
                   "first_interval_s": {"p50": float(np.median([t[1] for t in tb.values()]))},
                   "scene_duration_s": {"min": float(dur.min()), "p50": float(np.median(dur)), "max": float(dur.max())},
                   "pos_error_m": predictability(a, tb)}
        print(sp, json.dumps({k: v for k, v in res[sp].items() if k != "pos_error_m"}))
        for m, d in res[sp]["pos_error_m"].items():
            print(" ", m, {k: (v["p50"], v["p90"], v["p99"], v["n"]) for k, v in d.items()})
    json.dump(tbs, open(out_tb, "w"))
    json.dump(res, open(out_pred, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
