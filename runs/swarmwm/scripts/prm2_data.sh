#!/bin/bash
# PRM version 2 (predictive-receiver-model.md s9): counterfactual targets, label audit, offline analysis. R0, the 93
# row-1 A5 train scenes. Resumable (existing npz skipped, flags in $O/flags).
#   feats2   prm_cf.py per offset (checks SKIP and SEND(c) against the PAIR5 evals frame by frame; fails on mismatch)
#   audit    prm_analyse2.py audit: label error of version 1 (preserved files), executed / non-executed candidates
#   offline  prm_analyse2.py offline: stage A + matched-input direct utility baselines, fixed and tuned
# Gate: memory (MemAvailable >= 3 GB + 1 GB per process) and at most 18 - procs busy python workers (this correction has
# priority; a small oversubscription of the 15 CPUs is accepted, no other job is stopped).
# usage: prm2_data.sh [procs_feats=2] [jobs_offline=3]
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; PY=/home/uservutl/envs/semcom-a/bin/python
P=${1:-2}; J=${2:-3}; O=$R/runs/swarmwm/prm/v2; OUTD=$W/prm/feats_v2; ST=$O/status.log
mkdir -p $OUTD $O/logs $O/flags
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 COV2_SCENE_STRIDE=12
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json A5_SRC=$R/runs/swarmwm/a5/actions A5_OUT=$W/a5/pair5 A5_RX=c0.1
export PRM_SRC=pair5 PRM_OUT=$OUTD PRM_CH=R0 PRM_V1=$W/prm/v1_contaminated/feats
cd $R/swarmbridge/experiments/swarmwm/w0
say() { echo "$(date '+%F %T') $*" >> $ST; }
waitres() {   # $1 name, $2 procs
  local n=0
  while true; do
    local mem=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
    local np=$(ps -u uservutl -o pcpu=,comm= | awk '$2 ~ /python/ && $1 > 30' | wc -l)
    if [ "$mem" -ge $((3000 + 1000 * $2)) ] && [ "$np" -le $((18 - $2)) ]; then return 0; fi
    [ $((n % 6)) -eq 0 ] && say "waiting for resources before $1 (MemAvailable ${mem} MB, busy python workers $np)"
    n=$((n + 1)); sleep 300
  done
}
if [ ! -f $O/flags/feats2_R0.done ]; then
  say "feats2 start (procs $P)"
  for OFF in 1 2 4 5 7 8 10 11; do
    waitres "feats2 offset $OFF" $P
    COV2_SCENE_OFFSET=$OFF $PY -I prm_cf.py $W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json \
      $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt \
      $OUTD/summary_off${OFF}.json --max_scenes 0 --procs $P --nboot 1 --arms O-OBJT > $O/logs/feats2_off${OFF}.log 2>&1
    rc=$?; say "feats2 offset $OFF rc=$rc"; [ $rc -ne 0 ] && { say "STOP feats2"; exit $rc; }
  done
  N=$(ls $OUTD/prm2_scene_*.npz | grep -c "scene_[0-9]*.npz")
  [ "$N" -ge 93 ] || { say "STOP: feats2 finished with $N of 93 scenes"; exit 3; }
  touch $O/flags/feats2_R0.done; say "feats2 DONE ($N scenes)"
fi
if [ ! -f $O/flags/audit.done ]; then
  $PY -I prm_analyse2.py audit > $O/logs/audit.log 2>&1; rc=$?; say "audit exit $rc"
  [ $rc -eq 0 ] && touch $O/flags/audit.done || exit $rc
fi
if [ ! -f $O/flags/offline.done ]; then
  waitres offline $J; say "offline start (jobs $J)"
  PRM_JOBS=$J $PY -I prm_analyse2.py offline > $O/logs/offline.log 2>&1; rc=$?; say "offline exit $rc"
  [ $rc -eq 0 ] && touch $O/flags/offline.done || exit $rc
fi
say "PRM2 DATA DONE"
