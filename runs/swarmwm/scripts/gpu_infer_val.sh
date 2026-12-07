#!/bin/bash
# GPU part (run under fd_gpulock_win.py): per-UAV detections on the 30 val scenes of the downloaded UAV3D v1.0 rows.
# Test scenes are NOT processed here (kept for the locked evaluation).
set -u
R=/mnt/c/Users/USER/Documents/SwarmBridge
LOG=$R/runs/swarmwm/logs/gpu_infer_val.log
OUT=/home/uservutl/work/swarmwm/det_val
SCENES=$(/home/uservutl/envs/semcom-a/bin/python -I -c "import json; print(','.join(json.load(open('$R/runs/swarmwm/uav3d_v1_manifest.json'))['val']))")
mkdir -p "$OUT"; cp "$R/swarmbridge/experiments/swarmwm/perception/infer_v1.py" /home/uservutl/work/uav3d_collab/infer_v1.py
cd /home/uservutl/work/uav3d_collab
echo "$(date -Is) start val ($SCENES)" >> "$LOG"
/home/uservutl/envs/uav3d/bin/python infer_v1.py \
  configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/lowerbound/default.yaml \
  "$R/external/uav3d_ckpt/lowerbound.pth" "$R/runs/uav3d_comm/fusion/ego_s2/decoder.pt" "$OUT" --scenes "$SCENES" >> "$LOG" 2>&1
echo "$(date -Is) exit $?" >> "$LOG"
