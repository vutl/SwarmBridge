#!/bin/bash
# Verify every non-directory, non-*_seg.png entry of each UAV3D zip exists in the extraction with the same size.
SRC=/mnt/c/Users/USER/Documents/SwarmBridge/data/uav3d_v1.0
DST=/home/uservutl/data/uav3d
/home/uservutl/envs/semcom-a/bin/python -I - "$SRC" "$DST" <<'PY'
import os, sys, zipfile
src, dst = sys.argv[1], sys.argv[2]
allok = True
for z, base in [("v1.0.zip", dst)] + [(f, dst + "/v1.0/sweeps") for f in sorted(os.listdir(src)) if f.startswith("town")]:
    n = bad = seg = 0
    with zipfile.ZipFile(f"{src}/{z}") as zf:
        for i in zf.infolist():
            if i.is_dir():
                continue
            if i.filename.endswith("_seg.png") and z != "v1.0.zip":
                seg += 1; continue
            n += 1
            p = os.path.join(base, i.filename)
            if not os.path.isfile(p) or os.path.getsize(p) != i.file_size:
                bad += 1
                if bad <= 3: print("  MISMATCH", z, i.filename, flush=True)
    print(f"{z}: checked {n}, mismatches {bad}, seg skipped {seg}", flush=True)
    allok &= bad == 0 and n > 0
print("ALL_OK" if allok else "NOT_OK")
PY
