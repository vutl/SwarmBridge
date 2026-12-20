"""Early, GT-only part of the row-shift analysis (21/12), available before the full-pool detector caches finish.
Per train scene of the full manifest: the GT descriptors of uav3d_audit.scene_stats (duration, objects per frame,
distinct objects, ids dropped as 'bad', speed median / p90, moving share), computed with the same code and the same
'bad id' rule (> 30 m/s jump) as the audit, with empty detections; the detection descriptors (recall, FP, G groups)
are left out here and come from the full audit (uav3d_coverage_full.json). Then the row1 vs rows 2-5 comparison of
uav3d_shift.py on those keys. Train scenes only.
usage: python -I uav3d_gt_shift.py <gt_tracks_train.npz> <timebase.json> <manifest_full.json> <per_scene_out.json> <shift_out.json>
"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from uav3d_audit import NF, scene_stats  # noqa: E402
import uav3d_shift  # noqa: E402

GT_KEYS = ["duration_s", "obj_per_frame", "distinct_obj", "bad_ids", "speed_med", "speed_p90", "moving_share"]


def main(gt_npz, tb_path, man_path, per_out, shift_out):
    g = np.load(gt_npz)["a"]
    tb = json.load(open(tb_path))
    man = json.load(open(man_path))
    train = set(man["train"])
    names = [n for n in sorted({f"scene_{int(s):04d}" for s in np.unique(g[:, 0])}) if n in tb and n in train]
    empty = [[np.zeros((0, 3)) for _ in range(NF)] for _ in range(5)]
    per = {}
    for n in names:
        gs = g[g[:, 0] == int(n.split("_")[1])][:, 1:5]
        T = np.asarray(tb[n], float)
        bad, pos = set(), collections.defaultdict(dict)
        for row in gs:
            pos[int(row[0])][int(row[1])] = row[2:4]
        for inst, fr in pos.items():
            for f in fr:
                if f + 1 in fr and np.linalg.norm(fr[f + 1] - fr[f]) / (T[f + 1] - T[f]) > 30.0:
                    bad.add(inst)
                    break
        s = scene_stats(n, T, empty, gs, bad)
        per[n] = {k: s[k] for k in GT_KEYS} | {"row": man["scenes"][n]["row"]}
    json.dump(dict(note="GT-only descriptors (uav3d_audit.scene_stats with empty detections)", per_scene=per),
              open(per_out, "w"), indent=1)
    uav3d_shift.main(per_out, shift_out, GT_KEYS)


if __name__ == "__main__":
    main(*sys.argv[1:6])
