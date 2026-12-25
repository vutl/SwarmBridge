#!/bin/bash
# PRM label scaling (predictive-receiver-model.md s9.5 second bullet; code prm_scale.py, tests test_prm_scale.py).
# Question: does the predicted receiver state z add to the matched-input direct utility scorer S+AB+PRMg as the number of
# counterfactual-label scenes grows (sizes 93 / 300 / 500 / ~600, leave-one-row-out, leave-one-town-out)?
# Scenes: the full-pool train scenes of label-scaling.md s8 minus the 93 December scenes (already extracted by prm2_data.sh)
# minus the 47 closed-loop evaluation scenes (row-1 offsets 0, 3, 6, 9: 12 design + 35 OOF), which are never used for
# training or testing here. Val and test are never read.
# Stages (resumable, flags in $O/flags, status $O/status.log, exit codes and completeness checks):
#   wait     runs/swarmwm/prm/v2/flags/offline.done (the December v2 rows must be complete and analysed)
#   extract  prm_cf.py (version 2 targets + AB belief features, PRM_SRC=pair5_full) in chunks of 60 scenes on the
#            full-pool PAIR5 files; inputs det_train_full / gt_full / tracks_train_full as chan_labels in ctl_closed.sh
#            stage 3; each chunk checks that every scene file exists before its flag is written
#   cache    prm_scale.py cache (join into memory-mapped .npy; exit 3 if incomplete)
#   fit      prm_scale.py fit per group: scale, loro, loto, rcv (stage A cross-fitted, stage B five arms)
#   offline  prm_scale.py offline (scaling curve on E, contrasts vs S+AB+PRMg, LORO / LOTO vs random CV)
# Gate before every heavy step: MemAvailable >= 3 GB + 1 GB (extract) or 2.5 GB (fit) per process, and at most
# 18 - procs busy python workers (CPU > 30%), re-checked every 5 min. No other job is touched.
# usage: prm2_scale.sh [procs_extract=2] [procs_fit=2]
# Launch hidden: runs/swarmwm/scripts/launch_hidden.ps1 "bash /mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/scripts/prm2_scale.sh 2 2"
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; PY=/home/uservutl/envs/semcom-a/bin/python
PX=${1:-2}; PF=${2:-2}; O=$R/runs/swarmwm/prm/v2/scale; F=$O/flags; ST=$O/status.log; V2=$R/runs/swarmwm/prm/v2
OUTD=$W/prm/feats_v2full; CH=60
mkdir -p $O/logs $O/runs $F $OUTD $W/prm/scale
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json A5_RX=c0.1
cd $R/swarmbridge/experiments/swarmwm/w0
say() { echo "$(date '+%F %T') $*" >> $ST; }
waitres() {   # $1 name, $2 procs, $3 GB per process
  local n=0
  while true; do
    local mem=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
    local np=$(ps -u uservutl -o pcpu=,comm= | awk '$2 ~ /python/ && $1 > 30' | wc -l)
    if [ "$mem" -ge $((3000 + $3 * $2)) ] && [ "$np" -le $((18 - $2)) ]; then return 0; fi
    [ $((n % 6)) -eq 0 ] && say "waiting for resources before $1 (MemAvailable ${mem} MB, busy python workers $np)"
    n=$((n + 1)); sleep 300
  done
}
say "prm2_scale start (procs extract $PX, fit $PF)"
n=0
until [ -f $V2/flags/offline.done ]; do
  [ $((n % 12)) -eq 0 ] && say "waiting for prm2_data.sh (offline.done)"
  n=$((n + 1)); sleep 600
done
# ---------------------------------------------------------------------------------------------- extraction
NS=$($PY -I prm_scale.py scenes 2>>$O/logs/scenes.log | $PY -I -c "import json,sys; print(json.load(sys.stdin)['extract'])")
[ -n "$NS" ] || { say "STOP: could not list the extraction scenes"; exit 2; }
NCH=$(( (NS + CH - 1) / CH )); say "extraction list: $NS scenes in $NCH chunks of $CH"
for i in $(seq 0 $((NCH - 1))); do
  [ -f $F/extract_$i.done ] && continue
  TB=$O/tb_chunk_$i.json
  $PY -I prm_scale.py scenes --tb $TB --chunk $CH --chunk_i $i >> $O/logs/scenes.log 2>&1 || { say "STOP: tb chunk $i"; exit 2; }
  waitres "extract chunk $i" $PX 1000; say "extract chunk $i start"
  PRM_SRC=pair5_full PRM_PAIR=$W/a5/pair5_full PRM_ACT=$R/runs/swarmwm/a5/actions_full PRM_OUT=$OUTD PRM_CH=R0 \
    $PY -I prm_cf.py $W/det_train_full $TB $W/gt_full/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 \
    $W/w0/tracks_train_full_m0.npz $W/w0/run1/objt_s0.pt $O/runs/extract_$i.json --max_scenes 0 --procs $PX --nboot 1 \
    --arms O-OBJT > $O/logs/extract_$i.log 2>&1
  rc=$?; say "extract chunk $i exit $rc"
  [ $rc -ne 0 ] && { say "STOP extract chunk $i"; exit $rc; }
  $PY -I - $TB $OUTD <<'PYEOF' >> $O/logs/extract_$i.log 2>&1
import json, sys
from pathlib import Path
names = list(json.load(open(sys.argv[1])))
miss = [n for n in names if not (Path(sys.argv[2]) / f"prm2_{n}.npz").exists()]
print("chunk complete" if not miss else f"INCOMPLETE {len(miss)}: {miss[:5]}")
sys.exit(0 if not miss else 3)
PYEOF
  rc=$?; [ $rc -ne 0 ] && { say "STOP: extract chunk $i incomplete"; exit 3; }
  touch $F/extract_$i.done
done
say "extraction DONE"
# ---------------------------------------------------------------------------------------------- cache, fit, offline
if [ ! -f $F/cache.done ]; then
  waitres cache 1 1000; say "cache start"
  $PY -I prm_scale.py cache > $O/logs/cache.log 2>&1; rc=$?; say "cache exit $rc"
  [ $rc -ne 0 ] && { say "STOP at cache"; exit $rc; }
  touch $F/cache.done
fi
for g in scale loro loto rcv; do
  [ -f $F/fit_$g.done ] && continue
  waitres "fit $g" $PF 2500; say "fit $g start (procs $PF)"
  $PY -I prm_scale.py fit --procs $PF --groups $g >> $O/logs/fit_$g.log 2>&1; rc=$?; say "fit $g exit $rc"
  [ $rc -ne 0 ] && { say "STOP at fit $g"; exit $rc; }
  touch $F/fit_$g.done
done
if [ ! -f $F/offline.done ]; then
  waitres offline 1 2000; say "offline start"
  $PY -I prm_scale.py offline --nboot 1000 > $O/logs/offline.log 2>&1; rc=$?; say "offline exit $rc"
  [ $rc -ne 0 ] && { say "STOP at offline"; exit $rc; }
  touch $F/offline.done
fi
say "PRM2 SCALE DONE"
