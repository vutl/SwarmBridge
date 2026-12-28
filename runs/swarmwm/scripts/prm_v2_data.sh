#!/bin/bash
# Full-pool data of the PRM rules after the normalisation fix (predictive-receiver-model.md s9.11); runs after a5_labels_v2.sh.
#   labels   a5scale.py cache on December pair5 + regenerated pair5_full_v2 (work dir $W/a5_v2, links to the inputs)
#   extract  prm_cf.py version-2 targets, inputs and AB of the 546 training scenes (chunks of 60, as prm2_scale.sh)
#   geom     prm_geom.py for the 686 scenes (47 closed-loop scenes: also OBJ-T inputs and AB, evaluation only)
#   aplab    AP reference curve (639 training scenes) and U_ap labels
#   cache    prm_scale.py cache -> $W/prm/scale_v2
# Nothing is trained here. Version-1 data are kept. Resumable. usage: prm_v2_data.sh [procs=6]   (launch hidden)
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; PY=/home/uservutl/envs/semcom-a/bin/python; P=${1:-6}
O=$R/runs/swarmwm/prm/v2n; F=$O/flags; ST=$O/status.log; A5=$W/a5_v2; FE=$W/prm/feats_v2full_n; GE=$W/prm/objective/geom_v2
mkdir -p $F $O/logs $O/runs $A5 $FE $GE $W/prm/scale_v2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PLAN_VALID=$R/runs/swarmwm/planning3/validity.json A5_RX=c0.1
export PRMS_WORK=$W/prm/scale_v2 PRMS_LABELS=$A5/scale/cache PRMS_V2_FULL=$FE PRMS_RES=$O/scale PRM_CH=R0
export PRM_SRC=pair5_full PRM_PAIR=$W/a5/pair5_full_v2 PRM_ACT=$W/a5/actions_full_v2
unset OBJT_NORM
cd $R/swarmbridge/experiments/swarmwm/w0
IN="$W/gt_full/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_full_m0.npz $W/w0/run1/objt_s0.pt"
say() { echo "$(date '+%F %T') $*" >> $ST; }
waitmem() { local n=0; while true; do local m=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo); [ "$m" -ge "$2" ] && return 0
  [ $((n % 6)) -eq 0 ] && say "waiting for memory before $1 ($m MB)"; n=$((n + 1)); sleep 300; done; }
fin() { [ $2 -eq 0 ] && touch $F/$1.done && say "$1 done" || { say "STOP: $1 failed (exit $2)"; exit 3; }; }
say "prm v2 data start (procs $P)"
until [ -f $R/runs/swarmwm/a5/labels_v2/686.done ]; do sleep 600; done
if [ ! -f $F/labels.done ]; then
  ln -sfn $W/a5/pair5 $A5/pair5; ln -sfn $W/a5/pair5_full_v2 $A5/pair5_full; ln -sfn $W/a5/labels.npz $A5/labels.npz
  waitmem labels 4500; A5_WORK=$A5 $PY -I a5scale.py cache --procs $P > $O/logs/labels.log 2>&1; fin labels $?
fi
for i in $(seq 0 9); do
  [ -f $F/extract_$i.done ] && continue
  TB=$O/tb_$i.json; $PY -I prm_scale.py scenes --tb $TB --chunk 60 --chunk_i $i >> $O/logs/scenes.log 2>&1 || { say "STOP: list $i"; exit 3; }
  waitmem "extract $i" $((1500 + 800 * P)); say "extract $i start"
  PRM_OUT=$FE $PY -I prm_cf.py $W/det_train_full $TB $IN $O/runs/extract_$i.json --max_scenes 0 --procs $P --nboot 1 --arms O-OBJT > $O/logs/extract_$i.log 2>&1
  $PY -I -c "
import json, os, sys
sys.exit(any(not os.path.exists('$FE/prm2_%s.npz' % n) for n in json.load(open('$TB'))))"; fin extract_$i $?
done
if [ ! -f $F/geom.done ]; then
  waitmem geom $((1500 + 800 * P)); say "geom start"
  PRMG_OUT=$GE $PY -I prm_geom.py $W/det_train_full $R/runs/swarmwm/data_audit/timebase_trainval_full.json $IN $O/runs/geom.json --max_scenes 0 --procs $P --nboot 1 \
    --arms O-OBJT > $O/logs/geom.log 2>&1
  say "geom exit $? ($(ls $GE | grep -c 'npz$') files)"; [ "$(ls $GE | grep -c '^geom_scene_[0-9]*.npz$')" -ge 686 ]; fin geom $?
fi
[ -f $F/aplab.done ] || { waitmem aplab 4500; $PY -I prm_aplab.py ref --src v2 --procs $P > $O/logs/aplab.log 2>&1 && $PY -I prm_aplab.py labels --src v2 --procs $P >> $O/logs/aplab.log 2>&1; fin aplab $?; }
[ -f $F/cache.done ] || { waitmem cache 4500; $PY -I prm_scale.py cache > $O/logs/cache.log 2>&1; fin cache $?; }
say "PRM V2 DATA DONE"
