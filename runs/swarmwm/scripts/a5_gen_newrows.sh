#!/bin/bash
# FROZEN row-1 A5 models on the NEW train rows (rows 2-5), before any retraining (workplan-2026-12-21 s1, coordinator
# amendment 21/12). Nothing is refit: models_round1 / models_round2, thresholds_round1 / arms_round2, validity.json,
# OBJ-T run1/objt_s0.pt and receiver Rc0.1 are reused as they are.
# Scenes: 6 per new town-row cell (16 cells, evenly spaced in sorted order) = 96 train scenes. Scene selection is done
# by a timebase file holding only those scenes (planning3 / coverage2 take names = GT n timebase; those files are not
# edited). Inputs: the full-pool caches of uav3d_full_cpu.sh (det_train_full, gt_full, timebase_trainval_full,
# tracks_train_full_m0). Resumable via flags in a5/gen_newrows/. usage: a5_gen_newrows.sh [procs=6]
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/a5; F=$O/gen_newrows
A=$R/runs/swarmwm/data_audit; PY=/home/uservutl/envs/semcom-a/bin/python; P=${1:-6}; ST=$F/status.log
mkdir -p $F $O/logs
say() { echo "$(date '+%F %T') $*" >> $ST; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json
cd $R/swarmbridge/experiments/swarmwm/w0
say "waiting for the full-pool CPU chain (audit.done)"
until [ -f $W/full_flags/audit.done ]; do sleep 300; done
TB=$A/timebase_newrows_sel.json
if [ ! -f $TB ]; then
  $PY -I -c "
import json
man=json.load(open('$R/runs/swarmwm/uav3d_v1_manifest_full.json')); tb=json.load(open('$A/timebase_trainval_full.json'))
cells={}
for n in man['train']:
    r=man['scenes'][n]['row']
    if not r.endswith('_row1') and n in tb: cells.setdefault(r,[]).append(n)
sel=[]
for r,ns in sorted(cells.items()):
    ns=sorted(ns); k=6; sel+= [ns[int(i*len(ns)/k)] for i in range(k)]
json.dump({n:tb[n] for n in sorted(sel)}, open('$TB','w'))
json.dump(dict(rule='6 per new town-row cell, evenly spaced in sorted order', cells={r:len(v) for r,v in cells.items()}, scenes=sorted(sel)), open('$F/selection.json','w'), indent=1)
print(len(sel))" >> $ST 2>&1
fi
COMMON="$W/det_train_full $TB $W/gt_full/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_full_m0.npz $W/w0/run1/objt_s0.pt"
BASE="O-OBJT-Rc0.1 q3u-T0-Rc0.1 q3u-T9.21-Rc0.1 q3u-T25-Rc0.1 q3u-T50-Rc0.1 q3u-T100-Rc0.1 greedy-objt-L0-Rc0.1-Osn7 greedy-objt-L0.00003-Rc0.1-Osn7 greedy-objt-L0.0001-Rc0.1-Osn7 greedy-objt-L0.0003-Rc0.1-Osn7"
R1=$($PY -I -c "
import json; t=json.load(open('$O/thresholds_round1.json'))['thresholds']
print(' '.join(f'a5-{k}-T'+('%.5g'%v).replace('-','n')+'-Rc0.1' for k in ('gbdt_SC','mlp_SC','mlp_S') for v in t[k]))")
R2=$(cat $O/post/arms_round2.txt | tr ' ' '\n' | grep -E '^a5-(gbdt_SC|mlp_SC|mlp_S)-' | tr '\n' ' ')
echo "$BASE $R1" > $F/arms_r1.txt; echo "$R2" > $F/arms_r2.txt
if [ ! -f $F/r1.done ]; then
  say "r1 start ($(echo $BASE $R1 | wc -w) arms, models_round1, $P procs)"
  A5_MODELS=$W/a5/models_round1 PLAN_OUT=$O/gen_actions_newrows_r1 $PY -I planning3.py $COMMON $O/gen_newrows_r1.json \
    --max_scenes 0 --procs $P --nboot 200 --dump $W/a5/gen_newrows_r1.pkl.gz --arms $BASE $R1 > $O/logs/gen_newrows_r1.log 2>&1 \
    && touch $F/r1.done
  say "r1 exit $?"
fi
if [ ! -f $F/r2.done ]; then
  say "r2 start ($(echo $R2 | wc -w) arms, models_round2)"
  A5_MODELS=$W/a5/models_round2 PLAN_OUT=$O/gen_actions_newrows_r2 $PY -I planning3.py $COMMON $O/gen_newrows_r2.json \
    --max_scenes 0 --procs $P --nboot 200 --dump $W/a5/gen_newrows_r2.pkl.gz --arms $R2 > $O/logs/gen_newrows_r2.log 2>&1 \
    && touch $F/r2.done
  say "r2 exit $?"
fi
G=greedy-objt-Rc0.1-Osn7; Q=q3u-Rc0.1; GB=a5-gbdt_SC-Rc0.1; MC=a5-mlp_SC-Rc0.1; MS=a5-mlp_S-Rc0.1
export PLAN_MATCHED="$GB:$G,$MC:$G,$MS:$G,$GB:$Q,$MC:$Q,$MC:$MS,$GB:$MC" PLAN_RATES=0.05,0.08,0.10,0.12,0.15 PLAN_NBOOT=1000
for M in r1 r2; do
  [ -f $F/matched_$M.done ] && continue
  ARMS="$BASE $(cat $F/arms_$M.txt | tr ' ' '\n' | grep '^a5-' | tr '\n' ' ')"
  LOADS=$W/a5/gen_newrows_r1.pkl.gz; [ $M = r2 ] && LOADS=$W/a5/gen_newrows_r1.pkl.gz,$W/a5/gen_newrows_r2.pkl.gz
  $PY -I plan2_analyse.py $COMMON $O/gen_matched_newrows_$M.json --max_scenes 0 --procs 1 --nboot 1000 --load $LOADS \
    --arms $ARMS > $O/logs/gen_matched_newrows_$M.log 2>&1 && touch $F/matched_$M.done
  say "matched $M exit $?"
done
$PY -I newrows_analyse.py $W/a5/gen_newrows_r1.pkl.gz $W/a5/gen_newrows_r2.pkl.gz $TB $A/uav3d_coverage_full.json \
  $O/newrows_analysis.json > $O/logs/newrows_analysis.log 2>&1
say "newrows analysis exit $?"
say "NEWROWS DONE"
