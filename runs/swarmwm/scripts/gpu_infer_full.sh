#!/bin/bash
# GPU part (run under fd_gpulock_win.py): per-UAV detections for the NEW train and val scenes of the full 20-row
# manifest (runs/swarmwm/uav3d_v1_manifest_full.json), same command, checkpoint and decoder as gpu_infer_train.sh /
# gpu_infer_val.sh. New namespaces det_train_full / det_val_full: the old 140/30-scene caches are linked in as
# chunk_old* (not recomputed, not modified), new scenes go to chunk_nK (20 scenes each; reruns skip done chunks).
# Test scenes are never processed. Caveat as before: lowerbound.pth was trained on the official train scenes, so
# train detections are cleaner than val detections.
set -u
R=/mnt/c/Users/USER/Documents/SwarmBridge
PY=/home/uservutl/envs/semcom-a/bin/python
LOG=$R/runs/swarmwm/logs/gpu_infer_full.log
W=/home/uservutl/work/swarmwm
cp "$R/swarmbridge/experiments/swarmwm/perception/infer_v1.py" /home/uservutl/work/uav3d_collab/infer_v1.py
mkdir -p $W/det_train_full $W/det_val_full
for i in 0 1 2 3 4 5 6; do [ -e $W/det_train_full/chunk_old$i ] || ln -s $W/det_train/chunk$i $W/det_train_full/chunk_old$i; done
[ -e $W/det_val_full/chunk_old0 ] || ln -s $W/det_val $W/det_val_full/chunk_old0
cd /home/uservutl/work/uav3d_collab
for split in train val; do
  OUT=$W/det_${split}_full
  N=$($PY -I -c "
import json
new=json.load(open('$R/runs/swarmwm/uav3d_v1_manifest_full.json'))['$split']
old=set(json.load(open('$R/runs/swarmwm/uav3d_v1_manifest.json'))['$split'])
s=[x for x in new if x not in old]; print((len(s)+19)//20)")
  echo "$(date -Is) $split: $N new chunks" >> "$LOG"
  for ((i=0; i<N; i++)); do
    D=$OUT/chunk_n$i
    [ -f "$D/RUN_DONE" ] && continue
    mkdir -p "$D"
    SCENES=$($PY -I -c "
import json
new=json.load(open('$R/runs/swarmwm/uav3d_v1_manifest_full.json'))['$split']
old=set(json.load(open('$R/runs/swarmwm/uav3d_v1_manifest.json'))['$split'])
s=[x for x in new if x not in old]; print(','.join(s[20*$i:20*$i+20]))")
    echo "$SCENES" > "$D/scenes.txt"
    echo "$(date -Is) start $split chunk $i ($SCENES)" >> "$LOG"
    /home/uservutl/envs/uav3d/bin/python infer_v1.py \
      configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/lowerbound/default.yaml \
      "$R/external/uav3d_ckpt/lowerbound.pth" "$R/runs/uav3d_comm/fusion/ego_s2/decoder.pt" "$D" --scenes "$SCENES" >> "$LOG" 2>&1
    rc=$?
    echo "$(date -Is) $split chunk $i exit $rc" >> "$LOG"
    [ $rc -eq 0 ] && touch "$D/RUN_DONE"
  done
done
echo "$(date -Is) FULL_ALL_DONE" >> "$LOG"
