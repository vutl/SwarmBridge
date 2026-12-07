#!/bin/bash
# GPU part (run under fd_gpulock_win.py): per-UAV detections on the 140 TRAIN scenes (review R6: W0 training inputs),
# in 7 chunks of 20 scenes (bounded RAM in format_results; a failed chunk does not lose the others; reruns skip done
# chunks). Caveat recorded in s0-revision-r1.md: lowerbound.pth was trained on these official-train scenes, so these
# detections are cleaner than val/test detections (train-deployment shift).
set -u
R=/mnt/c/Users/USER/Documents/SwarmBridge
LOG=$R/runs/swarmwm/logs/gpu_infer_train.log
OUT=/home/uservutl/work/swarmwm/det_train
mkdir -p "$OUT"; cp "$R/swarmbridge/experiments/swarmwm/perception/infer_v1.py" /home/uservutl/work/uav3d_collab/infer_v1.py
cd /home/uservutl/work/uav3d_collab
for i in 0 1 2 3 4 5 6; do
  D=$OUT/chunk$i
  [ -f "$D/RUN_DONE" ] && continue
  mkdir -p "$D"
  SCENES=$(/home/uservutl/envs/semcom-a/bin/python -I -c "import json; t=json.load(open('$R/runs/swarmwm/uav3d_v1_manifest.json'))['train']; print(','.join(t[20*$i:20*$i+20]))")
  echo "$(date -Is) start chunk $i ($SCENES)" >> "$LOG"
  /home/uservutl/envs/uav3d/bin/python infer_v1.py \
    configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/lowerbound/default.yaml \
    "$R/external/uav3d_ckpt/lowerbound.pth" "$R/runs/uav3d_comm/fusion/ego_s2/decoder.pt" "$D" --scenes "$SCENES" >> "$LOG" 2>&1
  rc=$?
  echo "$(date -Is) chunk $i exit $rc" >> "$LOG"
  [ $rc -eq 0 ] && touch "$D/RUN_DONE"
done
echo "$(date -Is) TRAIN_ALL_DONE" >> "$LOG"
