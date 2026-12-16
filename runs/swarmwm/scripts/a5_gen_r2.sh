#!/bin/bash
# frozen ROUND-2 A5 models on the 35 out-of-fold train scenes (offsets 3/6/9), for a direct round-1 vs round-2
# generalisation comparison (16/12 review of ac5c3395). Baselines come from the round-1 run (gen_oof.pkl.gz, same scenes).
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/a5; F=$O/gen
PY=/home/uservutl/envs/semcom-a/bin/python; P=${1:-4}; ST=$F/status.log
say() { echo "$(date '+%F %T') $*" >> $ST; }
[ -d $W/a5/models_round2 ] || cp -r $W/a5/models $W/a5/models_round2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1 A5_MODELS=$W/a5/models_round2
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json COV2_SCENE_STRIDE=12 COV2_SCENE_OFFSETS=3,6,9
cd $R/swarmbridge/experiments/swarmwm/w0
COMMON="$W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt"
R2=$(cat $O/post/arms_round2.txt | tr ' ' '\n' | grep -E '^a5-(gbdt_SC|mlp_SC|mlp_S)-' | tr '\n' ' ')
echo "$R2" > $F/arms_oof_r2.txt
if [ ! -f $F/oof_r2.done ]; then
  say "oof_r2 start ($(echo $R2 | wc -w) arms, models_round2)"
  PLAN_OUT=$O/gen_actions_oof_r2 $PY -I planning3.py $COMMON $O/gen_oof_r2.json --max_scenes 0 --procs $P --nboot 200 \
    --dump $W/a5/gen_oof_r2.pkl.gz --arms $R2 > $O/logs/gen_oof_r2.log 2>&1 && touch $F/oof_r2.done
  say "oof_r2 exit $?"
fi
G=greedy-objt-Rc0.1-Osn7; Q=q3u-Rc0.1; QC=q3uc-Rc0.1; GB=a5-gbdt_SC-Rc0.1; MC=a5-mlp_SC-Rc0.1; MS=a5-mlp_S-Rc0.1
BASE=$(cat $F/arms_full.txt | tr ' ' '\n' | grep -v '^a5-' | tr '\n' ' ')
export PLAN_MATCHED="$GB:$G,$MC:$G,$MS:$G,$GB:$Q,$MC:$Q,$GB:$QC,$MC:$MS,$GB:$MC" PLAN_RATES=0.05,0.08,0.10,0.12,0.15 PLAN_NBOOT=1000
$PY -I plan2_analyse.py $COMMON $O/gen_matched_oof_r2.json --max_scenes 0 --procs 1 --nboot 1000 \
  --load $W/a5/gen_oof.pkl.gz,$W/a5/gen_oof_r2.pkl.gz --arms $BASE $R2 > $O/logs/gen_matched_oof_r2.log 2>&1 && touch $F/matched_oof_r2.done
say "matched oof_r2 exit $?"
