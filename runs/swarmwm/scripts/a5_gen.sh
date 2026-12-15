#!/bin/bash
# UAV3D coverage audit, generalisation of FROZEN A5 round-1 policies and planner baselines to more TRAIN scenes
# (reports/phases/2026-12-15_cisdm/uav3d-coverage-audit.md). Nothing is refit: models_round1, thresholds_round1,
# thresholds_tiesafe, validity.json and receiver Rc0.1 are reused as they are. Resumable (flags in a5/gen/).
#  G1 tie-safe classical rules on the 12 design scenes (offset 0)                 -> a5/closed_tiesafe.json
#  G2 out-of-fold for the A5 scorer: offsets 3,6,9 (35 scenes), baselines + learned + tie-safe classical -> a5/gen_oof.json
#  G3 in-sample for the A5 scorer: offsets 1,2,4,5,7,8,10,11 (93 scenes), core set -> a5/gen_insample.json
#  G4 O-closed oracle (GT, diagnostic) on the 35 out-of-fold scenes, L0 and L4     -> a5/gen_oof_oracle.json
# Waits for the A5 post pipeline (closed_round2.done) so the two do not compete for WSL memory (~0.7 GB per process).
# usage: a5_gen.sh [procs]
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/a5
PY=/home/uservutl/envs/semcom-a/bin/python; P=${1:-11}; F=$O/gen; ST=$F/status.log
mkdir -p $F $O/logs $W/a5
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1 A5_MODELS=$W/a5/models_round1
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json COV2_SCENE_STRIDE=12
cd $R/swarmbridge/experiments/swarmwm/w0
say() { echo "$(date '+%F %T') $*" >> $ST; }
COMMON="$W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt"

say "waiting for A5 post (closed_round2.done)"
until [ -f $O/post/closed_round2.done ]; do sleep 120; done
say "A5 post done"

arms_learned() {   # frozen round-1 rules x 5 thresholds; $1 = space-separated rule names
  $PY -I -c "
import json, sys; t=json.load(open('$O/thresholds_round1.json'))['thresholds']
print(' '.join(f'a5-{k}-T'+('%.5g'%v).replace('-','n')+'-Rc0.1' for k in sys.argv[1:] for v in t[k]))" $1
}
arms_tiesafe() {   # exact (round-trip) thresholds: the tie test compares the score with thr to 1e-9
  $PY -I -c "
import json; t=json.load(open('$O/thresholds_tiesafe.json'))['thresholds']
print(' '.join(f'a5-{k}-T'+('%.17g'%v[0]).replace('-','n')+'-Q%.6g-Rc0.1'%v[1] for k in t if not k.startswith('_') for v in t[k]))"
}
BASE="O-OBJT-Rc0.1 q3u-T0-Rc0.1 q3u-T9.21-Rc0.1 q3u-T25-Rc0.1 q3u-T50-Rc0.1 q3u-T100-Rc0.1 q3uc-T9.21-Rc0.1 q3uc-T25-Rc0.1 q3uc-T50-Rc0.1 q3uc-T100-Rc0.1 greedy-objt-L0-Rc0.1-Osn7 greedy-objt-L0.00003-Rc0.1-Osn7 greedy-objt-L0.0001-Rc0.1-Osn7 greedy-objt-L0.0003-Rc0.1-Osn7"
TS=$(arms_tiesafe)
FULL="$BASE $(arms_learned 'gbdt_SC mlp_SC mlp_S') $TS"
CORE="$BASE $(arms_learned 'gbdt_SC mlp_SC mlp_S')"
echo "$TS" > $F/arms_tiesafe.txt; echo "$FULL" > $F/arms_full.txt; echo "$CORE" > $F/arms_core.txt

run() {   # $1 tag, $2 offsets, $3 arms, $4 out json
  say "$1 start ($(echo $3 | wc -w) arms)"
  COV2_SCENE_OFFSETS=$2 PLAN_OUT=$O/gen_actions_$1 $PY -I planning3.py $COMMON $4 --max_scenes 0 --procs $P --nboot 200 \
    --dump $W/a5/gen_$1.pkl.gz --arms $3 > $O/logs/gen_$1.log 2>&1 && touch $F/$1.done
  say "$1 exit $?"
}
[ -f $F/tiesafe.done ] || run tiesafe 0 "$TS" $O/closed_tiesafe.json
[ -f $F/oof.done ] || run oof 3,6,9 "$FULL" $O/gen_oof.json
[ -f $F/insample.done ] || run insample 1,2,4,5,7,8,10,11 "$CORE" $O/gen_insample.json
if [ ! -f $F/oof_oracle.done ]; then
  SOP=-4.719170093536377   # round-1 s_op (a5/post/status.log 'oracle start'); labels.npz is rewritten by round 2
  say "oof oracle start s_op=$SOP"
  A5_SOP=$SOP COV2_SCENE_OFFSETS=3,6,9 PLAN_OUT=$O/gen_oracle_actions $PY -I a5oracle.py $COMMON $O/gen_oof_oracle.json \
    --max_scenes 0 --procs $P --nboot 200 --dump $W/a5/gen_oof_oracle.pkl.gz --arms ocl-L0-Rc0.1 ocl-L4-Rc0.1 \
    > $O/logs/gen_oof_oracle.log 2>&1 && touch $F/oof_oracle.done
  say "oof oracle exit $?"
fi
say "GEN DONE"
