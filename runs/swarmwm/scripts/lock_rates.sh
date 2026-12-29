#!/bin/bash
# Extra arms so that every rule of the confirmatory tests covers 0.12 kbit/s in nearly all bootstrap replicates (validation-lock.md s3; found in the
# rehearsal of 30/12). Out-of-fold scenes, R0. Thresholds: lock_lowthr.py (training rows) for the learned rules, fixed grid for the discrepancy rules.
#   part 1  ABPRMg and S (93 scenes, count label) at nominal 0.0075 and 0.015; q3uc with 110 m at T 0 and 4
#   part 2  q3u and q3uc with 75 m or no receiver set at T 250 and 1000 (they did not reach 0.12)
# usage: lock_rates.sh [procs=3] [max busy workers=18]    Resumable, launch hidden.
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; PY=/home/uservutl/envs/semcom-a/bin/python; P=${1:-3}; MAXW=${2:-18}
O=$R/runs/swarmwm/prm/lock; WD=$W/prm/lock; F=$O/flags; ST=$O/status.log; mkdir -p $F $O/logs $WD/dumps $WD/actions
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1 OMP_NUM_THREADS=1 COV2_SCENE_STRIDE=12 COV2_SCENE_OFFSETS=3,6,9
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json RXB_MODELS=$W/rxb/models CHAN_MODELS=$W/chan/models PRM_CH=R0 PRM_MODELS=$W/prm/v2/models
unset OBJT_NORM
cd $R/swarmbridge/experiments/swarmwm/w0
say() { echo "$(date '+%F %T') lock_rates: $*" >> $ST; }
waitres() { local n=0; while true; do
    local mem=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo) np=$(ps -u uservutl -o pcpu=,comm= | awk '$2 ~ /python/ && $1 > 30' | wc -l)
    [ "$mem" -ge $((1000 + 500 * $2)) ] && [ "$np" -le $((MAXW - $2)) ] && return 0
    [ $((n % 15)) -eq 0 ] && say "waiting for resources before $1 (MemAvailable ${mem} MB, busy $np)"; n=$((n + 1)); sleep 60; done; }
say "start (procs $P)"
[ -f $O/thr_low93.json ] || { $PY -I lock_lowthr.py $O/thr_low93.json > $O/logs/thr_low93.log 2>&1 || { say "STOP: thresholds"; exit 3; }; }
A1=$($PY -I -c "
import json; t=json.load(open('$O/thr_low93.json'))['thresholds']; g=lambda v: ('%.5g'%v).replace('-','n')
print(' '.join([f'a5-prm_ABPRMg-T{g(v)}-Rc0.1-CHR0-Vack' for v in t['ABPRMg']]+[f'a5-rxb_S-T{g(v)}-Rc0.1' for v in t['S']]+[f'q3uc-T{v}-Rc0.1-CHR0-SLG110' for v in (0,4)]))")
A2=$(for v in SLG SL0; do for q in q3u q3uc; do for t in 250 1000; do echo -n "$q-T$t-Rc0.1-CHR0-$v "; done; done; done)
for x in 1 2; do k=low${x}_R0_oof; [ -f $F/$k.done ] && continue; [ $x = 1 ] && a=$A1 || a=$A2
  waitres $k $P; say "$k start ($(echo $a | wc -w) arms)"
  PLAN_OUT=$WD/actions/R0_oof $PY -I planning3.py $W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 \
    $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt $O/$k.json --max_scenes 0 --procs $P --nboot 5 --dump $WD/dumps/$k.pkl.gz --arms $a > $O/logs/$k.log 2>&1
  rc=$?; say "$k exit $rc"; [ $rc -eq 0 ] && $PY -I -c "
import gzip, pickle, sys
d = pickle.load(gzip.open('$WD/dumps/$k.pkl.gz', 'rb')); sys.exit(0 if len(d) == 35 and all(a in d[s] for s in d for a in '''$a'''.split()) else 3)" && touch $F/$k.done || say "$k NOT flagged"
done
say "DONE"
