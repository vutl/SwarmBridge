"""R7 binding-constraint check: how many bits per UAV per frame do object-level messages need, versus what the uplink
can carry? Uses the per-UAV val detections (nuScenes-format JSON from infer_v1.py).

Message sizes (ASSUMED serialisation, stated in the report): detection = x, y (16 bit each, 1.6 cm over +-500 m), z (8),
l, w, h (8 each), yaw (8), vx, vy (10 each), score (6) -> 98 bits; + 16-bit object id for track / belief messages;
Kalman belief adds a 4x4 covariance (10 unique entries x 8 bit = 80) -> ~194 bits; per-message header 48 bits.

Usage: python -I demand_check.py <det dir> <out.json>
"""
import glob
import json
import os
import sys

import numpy as np

BITS = {"detection": 98, "track": 114, "belief_cov": 194}
THR = (0.1, 0.3, 0.5)


def main(det_dir, out):
    res = {}
    for prefix in ("agent", "agentft"):
        for j in range(5):
            p = None
            for root, _, files in os.walk(det_dir):
                for f in files:
                    if f.endswith(".json") and os.path.basename(root).startswith(f"{prefix}{j}") or \
                            (f.startswith(f"{prefix}{j}") and f.endswith(".json")):
                        p = os.path.join(root, f)
            if p is None:
                continue
            r = json.load(open(p))["results"]
            for t in THR:
                n = np.array([sum(1 for b in v if b["detection_score"] >= t) for v in r.values()])
                res.setdefault(f"{prefix}_thr{t}", []).append(n)
    summ = {}
    for k, arrs in res.items():
        n = np.concatenate(arrs)
        d = {"dets_per_uav_frame": {"mean": float(n.mean()), "p50": float(np.median(n)), "p90": float(np.quantile(n, .9)),
                                    "max": int(n.max())}}
        for m, b in BITS.items():
            d[f"kbit_per_uav_frame_{m}"] = round(float(n.mean()) * b / 1e3, 1)
            d[f"kbit_per_uav_frame_{m}_p90"] = round(float(np.quantile(n, .9)) * b / 1e3, 1)
        summ[k] = d
    json.dump(summ, open(out, "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
