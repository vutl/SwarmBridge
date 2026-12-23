#!/bin/bash
# PRM data (prm_data.py feats; predictive-receiver-model.md s3/s7) for the PAIR5 decisions of the 4 source arms on the
# 93 row-1 A5 train scenes (offsets 1 2 4 5 7 8 10 11, stride 12). Resumable per scene (existing npz skipped); waits for
# resources before each offset (busy python workers <= 15 - procs, MemAvailable >= 4.5 GB); completeness check (93).
# usage: prm_feats.sh [procs=2] [ch=R0] [max_scenes=0] [light]  (light: memory-only gate, MemAvailable >= 3 GB + 1 GB per
# process, for this light extraction at <= 2 processes; otherwise also busy python workers <= 15 - procs)
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; PY=/home/uservutl/envs/semcom-a/bin/python
P=${1:-2}; CHN=${2:-R0}; NS=${3:-0}; LIGHT=${4:-}
OUTD=$W/prm/feats; O=$R/runs/swarmwm/prm; mkdir -p $OUTD $O/logs $O/flags; ST=$O/status.log
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 COV2_SCENE_STRIDE=12
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json A5_SRC=$R/runs/swarmwm/a5/actions A5_OUT=$W/a5/pair5 A5_RX=c0.1
export PRM_OUT=$OUTD PRM_CH=$CHN
say() { echo "$(date '+%F %T') $*" >> $ST; }
waitres() {
  local n=0
  while true; do
    local mem=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
    local np=$(ps -u uservutl -o pcpu=,comm= | awk '$2 ~ /python/ && $1 > 30' | wc -l)
    if [ -n "$LIGHT" ]; then [ "$mem" -ge $((3000 + 1000 * P)) ] && return 0
    elif [ "$mem" -ge 4500 ] && [ "$np" -le $((15 - P)) ]; then return 0; fi
    [ $((n % 6)) -eq 0 ] && say "feats $CHN: waiting for resources (MemAvailable ${mem} MB, busy python workers $np)"
    n=$((n + 1)); sleep 600
  done
}
[ -f $O/flags/feats_$CHN.done ] && { say "feats $CHN already done"; exit 0; }
say "feats $CHN start (procs $P)"
for OFF in 1 2 4 5 7 8 10 11; do
  waitres
  export COV2_SCENE_OFFSET=$OFF
  $PY -I $R/swarmbridge/experiments/swarmwm/w0/prm_data.py feats $W/det_train \
    $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 \
    $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt $OUTD/summary_${CHN}_off${OFF}.json --max_scenes $NS --procs $P \
    --nboot 1 --arms O-OBJT > $O/logs/feats_${CHN}_off${OFF}.log 2>&1
  rc=$?; say "feats $CHN offset $OFF rc=$rc"; [ $rc -ne 0 ] && { say "STOP feats $CHN"; exit $rc; }
done
SUF=""; [ "$CHN" != R0 ] && SUF="_$CHN"
N=$(ls $OUTD/prm_scene_*${SUF}.npz 2>/dev/null | grep -c "scene_[0-9]*${SUF}.npz")
if [ "$NS" = 0 ] && [ "$N" -ge 93 ]; then touch $O/flags/feats_$CHN.done; say "feats $CHN DONE ($N scenes)"
else say "feats $CHN finished with $N scenes (expected 93; max_scenes $NS)"; fi
