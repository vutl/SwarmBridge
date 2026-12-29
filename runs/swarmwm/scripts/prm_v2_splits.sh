#!/bin/bash
# U_ap labels with the reference curve of the training scenes of each offline split (prm_aplab.py splits; predictive-receiver-model.md s10.9):
# 5 folds of the 93 scenes, then the 22 splits of the 639 clean scenes. usage: prm_v2_splits.sh [procs=3]   (launch hidden)
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; PY=/home/uservutl/envs/semcom-a/bin/python; P=${1:-3}
O=$R/runs/swarmwm/prm/v2n; F=$O/flags; ST=$O/status.log; mkdir -p $F $O/logs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $R/swarmbridge/experiments/swarmwm/w0
say() { echo "$(date '+%F %T') splits: $*" >> $ST; }
[ -f $F/splits_dec.done ] || { say "dec start"; PRMS_LABELS=$W/a5/scale/cache $PY -I prm_aplab.py splits --src dec --procs $P > $O/logs/splits_dec.log 2>&1; rc=$?; say "dec exit $rc"
  [ $rc -eq 0 ] && touch $F/splits_dec.done || { say "STOP: dec"; exit 3; }; }
[ -f $F/splits_v2.done ] || { say "v2 start"; PRMS_WORK=$W/prm/scale_v2 PRMS_LABELS=$W/a5_v2/scale/cache $PY -I prm_aplab.py splits --src v2 --procs $P > $O/logs/splits_v2.log 2>&1; rc=$?; say "v2 exit $rc"
  [ $rc -eq 0 ] && touch $F/splits_v2.done || { say "STOP: v2"; exit 3; }; }
say "SPLIT LABELS DONE"
