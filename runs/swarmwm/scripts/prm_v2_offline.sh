#!/bin/bash
# Offline comparison of the labels dU and U_ap on the regenerated full pool (prm_v2off.py; predictive-receiver-model.md s10.7):
# training size, geometry blocks (random CV), leave one row out, leave one town out. Evaluated after every group. Resumable.
# usage: prm_v2_offline.sh [procs=1] [threads per fit=2]   (launch hidden)
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; PY=/home/uservutl/envs/semcom-a/bin/python; P=${1:-1}
O=$R/runs/swarmwm/prm/v2n; F=$O/flags; ST=$O/status.log; mkdir -p $F $O/logs
export OMP_NUM_THREADS=${2:-2} MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PRMS_WORK=$W/prm/scale_v2 PRMS_LABELS=$W/a5_v2/scale/cache
cd $R/swarmbridge/experiments/swarmwm/w0
say() { echo "$(date '+%F %T') offline: $*" >> $ST; }
waitmem() { local n=0; while true; do local m=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo); [ "$m" -ge $((1200 + 2300 * P)) ] && return 0
  [ $((n % 15)) -eq 0 ] && say "waiting for memory before $1 ($m MB)"; n=$((n + 1)); sleep 120; done; }
say "start (procs $P, threads $OMP_NUM_THREADS)"
for g in scale rcv geo loro loto; do
  [ -f $F/off_$g.done ] && continue
  waitmem $g; say "fit $g start"
  $PY -I prm_v2off.py fit --groups $g --procs $P > $O/logs/off_$g.log 2>&1; rc=$?; say "fit $g exit $rc"
  [ $rc -eq 0 ] || { say "STOP: $g"; exit $rc; }
  touch $F/off_$g.done
  $PY -I prm_v2off.py eval > $O/logs/off_eval.log 2>&1; say "eval after $g exit $?"
done
say "OFFLINE LABELS DONE"
