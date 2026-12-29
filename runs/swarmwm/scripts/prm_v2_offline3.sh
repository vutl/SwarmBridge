#!/bin/bash
# Offline comparison of the labels on the 639 clean scenes, everything estimated on the training scenes of the split first (prm_v2off.py; s10.9, s10.11):
# du, apl, btl, and dul, bts (operating score of the split); the pooled reference (ap) last, as a
# sensitivity analysis. Replaces prm_v2_offline2.sh; reuses its finished fits. Evaluated after every group. Resumable.
# usage: prm_v2_offline3.sh [procs=1] [threads per fit=2]   (launch hidden, after prm_v2_splits.sh)
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; PY=/home/uservutl/envs/semcom-a/bin/python; P=${1:-1}
O=$R/runs/swarmwm/prm/v2n; F=$O/flags; ST=$O/status.log; mkdir -p $F $O/logs
export OMP_NUM_THREADS=${2:-2} MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PRMS_WORK=$W/prm/scale_v2 PRMS_LABELS=$W/a5_v2/scale/cache
cd $R/swarmbridge/experiments/swarmwm/w0
say() { echo "$(date '+%F %T') offline3: $*" >> $ST; }
waitmem() { local n=0; while true; do local m=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo); [ "$m" -ge $((1000 + 1900 * P)) ] && return 0
  [ $((n % 15)) -eq 0 ] && say "waiting for memory before $1 ($m MB)"; n=$((n + 1)); sleep 120; done; }
say "start (procs $P, threads $OMP_NUM_THREADS)"
for x in scale:du,apl,btl,dul,bts rcv:du,apl,btl,dul,bts loto:du,apl,btl,dul,bts loro:du,apl,btl,dul,bts geo:du,apl scale:ap rcv:ap loto:ap loro:ap; do
  g=${x%%:*}; l=${x##*:}; k=off3_${g}_${l//,/-}
  [ -f $F/$k.done ] && continue
  waitmem $k; say "fit $g $l start"
  $PY -I prm_v2off.py fit --groups $g --labs $l --procs $P > $O/logs/$k.log 2>&1; rc=$?; say "fit $g $l exit $rc"
  [ $rc -eq 0 ] || { say "STOP: $k"; exit $rc; }
  touch $F/$k.done
  $PY -I prm_v2off.py eval > $O/logs/off3_eval.log 2>&1; say "eval after $k exit $?"
done
say "OFFLINE LABELS DONE"
