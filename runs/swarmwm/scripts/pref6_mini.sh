#!/bin/bash
# PRef pref6 exact-DP mini check, restarted 27/12: the 26/12 run hung after a worker was killed for memory (one cell needs up
# to 10.3 GB). Pass 1: K = 2 then K = 3 with a 2 GB cap per cell while the other chains run. Pass 2: the deferred cells without
# a cap, only when at least 10.8 GB is available (other chains finished). Pass 1 also stops a cell after 90 min (one cell spun
# at its memory cap for 13 h). Resumable; flags as in pref6_plan.sh.
R=/mnt/c/Users/USER/Documents/SwarmBridge; D=$R/runs/swarmwm/a1/pref6; PY=/home/uservutl/envs/semcom-a/bin/python; ST=$D/status.log
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $R/swarmbridge/experiments/swarmwm/a1
log() { echo "$(date '+%F %T') $*" >> $ST; }
avail() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }
for pass in capped full; do
  for K in 2 3; do
    n=mini; [ $K = 3 ] && n=mini_k3
    [ -f $D/flags/$n.done ] && continue
    need=3500; cap=2; mm=90; [ $pass = full ] && { need=10800; cap=0; mm=0; }
    i=0; while [ $(avail) -lt $need ]; do [ $((i % 24)) -eq 0 ] && log "$n $pass waiting for $need MB"; i=$((i + 1)); sleep 300; done
    log "$n $pass start"
    PREF6_MINI_K=$K PREF6_MINI_MAXGB=$cap PREF6_MINI_MAXMIN=$mm $PY -I pref6_plan.py --stage mini --procs 1 >> $D/logs/$n.log 2>&1
    rc=$?; log "$n $pass exit $rc"; [ $rc -eq 0 ] && touch $D/flags/$n.done
  done
done
log "PREF6 MINI DONE"
