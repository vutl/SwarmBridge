#!/bin/bash
# GPU part (run under fd_gpulock_win.py): per-UAV detections for the NEW train and val scenes of the full 20-row
# manifest (runs/swarmwm/uav3d_v1_manifest_full.json), same command, checkpoint and decoder as gpu_infer_train.sh /
# gpu_infer_val.sh. New namespaces det_train_full / det_val_full: the old 140/30-scene caches are linked in as
# chunk_old* (not recomputed, not modified), new scenes go to chunk_nK (20 scenes each; reruns skip done chunks).
# Test scenes are never processed. Caveat as before: lowerbound.pth was trained on the official train scenes, so
# train detections are cleaner than val detections.
# 21/12 rev2: the first launch lost chunks 0-1 to the OOM killer (WSL RAM full from concurrent CPU jobs). Now:
#   - before each chunk, wait until MemAvailable >= MEM_MB (default 3500);
#   - 1 loader worker (INFER_WORKERS=1; detections do not depend on it);
#   - up to 4 passes over all chunks; FULL_ALL_DONE only when every chunk has RUN_DONE, else FULL_INCOMPLETE.
set -u
R=/mnt/c/Users/USER/Documents/SwarmBridge
PY=/home/uservutl/envs/semcom-a/bin/python
LOG=$R/runs/swarmwm/logs/gpu_infer_full.log
W=/home/uservutl/work/swarmwm
MEM_MB=3500
export INFER_WORKERS=1
cp "$R/swarmbridge/experiments/swarmwm/perception/infer_v1.py" /home/uservutl/work/uav3d_collab/infer_v1.py
mkdir -p $W/det_train_full $W/det_val_full
for i in 0 1 2 3 4 5 6; do [ -e $W/det_train_full/chunk_old$i ] || ln -s $W/det_train/chunk$i $W/det_train_full/chunk_old$i; done
[ -e $W/det_val_full/chunk_old0 ] || ln -s $W/det_val $W/det_val_full/chunk_old0
cd /home/uservutl/work/uav3d_collab
memwait() { local n=0; while [ "$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)" -lt $MEM_MB ]; do
  [ $((n % 15)) -eq 0 ] && echo "$(date -Is) waiting for memory (MemAvailable < $MEM_MB MB)" >> "$LOG"; n=$((n+1)); sleep 120; done; }
scenes_of() { $PY -I -c "
import json
new=json.load(open('$R/runs/swarmwm/uav3d_v1_manifest_full.json'))['$1']
old=set(json.load(open('$R/runs/swarmwm/uav3d_v1_manifest.json'))['$1'])
s=[x for x in new if x not in old]
print((len(s)+19)//20 if $2 < 0 else ','.join(s[20*$2:20*$2+20]))"; }
for pass in 1 2 3 4; do
  todo=0
  for split in train val; do
    OUT=$W/det_${split}_full
    N=$(scenes_of $split -1)
    echo "$(date -Is) pass $pass $split: $N new chunks" >> "$LOG"
    for ((i=0; i<N; i++)); do
      D=$OUT/chunk_n$i
      [ -f "$D/RUN_DONE" ] && continue
      mkdir -p "$D"
      SCENES=$(scenes_of $split $i)
      echo "$SCENES" > "$D/scenes.txt"
      memwait
      echo "$(date -Is) start $split chunk $i ($SCENES)" >> "$LOG"
      /home/uservutl/envs/uav3d/bin/python infer_v1.py \
        configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/lowerbound/default.yaml \
        "$R/external/uav3d_ckpt/lowerbound.pth" "$R/runs/uav3d_comm/fusion/ego_s2/decoder.pt" "$D" --scenes "$SCENES" >> "$LOG" 2>&1
      rc=$?
      echo "$(date -Is) $split chunk $i exit $rc" >> "$LOG"
      if [ $rc -eq 0 ]; then touch "$D/RUN_DONE"; else todo=$((todo+1)); fi
    done
  done
  [ $todo -eq 0 ] && { echo "$(date -Is) FULL_ALL_DONE" >> "$LOG"; exit 0; }
  echo "$(date -Is) pass $pass: $todo chunks failed, retrying" >> "$LOG"
done
echo "$(date -Is) FULL_INCOMPLETE" >> "$LOG"
exit 1
