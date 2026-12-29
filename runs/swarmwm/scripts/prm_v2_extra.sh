#!/bin/bash
# The remaining rules of the main table on the 639 training scenes (validation-lock.md s2): scalar label ABPRMgV2Bt, sender only SV2 (count label),
# privileged SCV2Ap (U_ap). Waits for the models of prm_v2_closed.sh v2 (control and memory), trains (prm_v2extra.py), then closed loop R0 OOF, design.
# usage: prm_v2_extra.sh [procs=3] [max busy workers=17] ; DRY=1 prints.   Resumable, launch hidden.
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; PY=/home/uservutl/envs/semcom-a/bin/python
P=${1:-3}; MAXW=${2:-17}; DRY=${DRY:-0}; O=$R/runs/swarmwm/prm/v2n; WD=$W/prm/v2n; F=$O/flags; ST=$O/status.log
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1 OMP_NUM_THREADS=1 COV2_SCENE_STRIDE=12
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json RXB_MODELS=$W/rxb/models CHAN_MODELS=$W/chan/models PRM_CH=R0
unset OBJT_NORM
cd $R/swarmbridge/experiments/swarmwm/w0
COMMON="$W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt"
say() { [ "$DRY" = 1 ] && echo "# $*" || echo "$(date '+%F %T') v2extra: $*" >> $ST; }
waitres() {   # $1 name, $2 procs, $3 MB per process
  [ "$DRY" = 1 ] && return 0
  local n=0
  while true; do
    local mem=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo) np=$(ps -u uservutl -o pcpu=,comm= | awk '$2 ~ /python/ && $1 > 30' | wc -l)
    [ "$mem" -ge $((1500 + ${3:-800} * $2)) ] && [ "$np" -le $((MAXW - $2)) ] && return 0
    [ $((n % 15)) -eq 0 ] && say "waiting for resources before $1 (MemAvailable ${mem} MB, busy $np)"
    n=$((n + 1)); sleep 120
  done
}
say "start (procs $P)"
if [ "$DRY" != 1 ]; then
  until [ -f $F/train_v2.done ]; do sleep 120; done
  if [ ! -f $F/train_v2extra.done ]; then
    waitres "train v2extra" 1 2900; say "train v2extra start"
    OMP_NUM_THREADS=3 PRMS_WORK=$W/prm/scale_v2 PRMS_LABELS=$W/a5_v2/scale/cache $PY -I prm_v2extra.py --out $WD --thr $O --control $WD/models_v2 > $O/logs/train_v2extra.log 2>&1
    rc=$?; say "train v2extra exit $rc"; [ $rc -eq 0 ] && touch $F/train_v2extra.done || { say "STOP: train v2extra"; exit 3; }
  fi
fi
for tag in oof design; do for x in v2bt:ABPRMg:V2Bt v2apx:SC:V2Ap v2s:S:V2; do
  IFS=: read s r u <<< "$x"; key=closed_R0_${tag}_${s}_$r; offs=0; ns=12; [ $tag = oof ] && offs=3,6,9 && ns=35
  [ -f $F/$key.done ] && continue
  [ "$DRY" = 1 ] && { echo "[$key] a5-prm_$r$u"; continue; }
  arms=$($PY -I -c "
import json; t=json.load(open('$O/thr_$s.json'))['thresholds']['$r']
print(' '.join('a5-prm_$r$u-T'+('%.5g'%v).replace('-','n')+'-Rc0.1-CHR0-Vack' for v in t))")
  waitres $key $P; say "$key start ($(echo $arms | wc -w) arms)"
  PRM_MODELS=$WD/models_$s COV2_SCENE_OFFSETS=$offs PLAN_OUT=$WD/actions/R0_$tag $PY -I planning3.py $COMMON $O/$key.json --max_scenes 0 --procs $P --nboot 5 \
    --dump $WD/dumps/$key.pkl.gz --arms $arms > $O/logs/$key.log 2>&1
  rc=$?; say "$key exit $rc"
  [ $rc -eq 0 ] && $PY -I -c "
import gzip, pickle, sys
d = pickle.load(gzip.open('$WD/dumps/$key.pkl.gz', 'rb')); sys.exit(0 if len(d) == $ns and all(a in d[s] for s in d for a in '''$arms'''.split()) else 3)" && touch $F/$key.done || say "$key NOT flagged"
done; done
say "DONE"
