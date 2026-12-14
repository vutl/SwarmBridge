#!/bin/bash
# A5 post-chain pipeline (prereg 2026-12-15_cisdm/a5-prereg.md s5-s6, order of work 4-6). Runs unattended, resumable
# (step flags in runs/swarmwm/a5/post/). Progress: runs/swarmwm/a5/post/status.log.
#  1 offline analysis (labels at s_op from BG, diagnostics, CV)      -> a5/offline.json (copied to offline_round1.json)
#  2 final models + rate-matched thresholds                          -> a5/thresholds.json (+ _round1 copies)
#  3 closed loop, 12 design scenes (offset 0): every rule x 5 thresholds + own view -> a5/closed_round1.json
#  4 O-closed oracle (diagnostic, GT), lam grid                      -> a5/oracle_design.json
#  5 aggregation round: log A5-MLP(S+C) at the middle threshold on the 8 A5 offsets, PAIR5 on it, retrain on the
#    union, new thresholds, closed loop again                        -> a5/closed_round2.json
# usage: a5_post.sh [procs]
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/a5; S=$R/runs/swarmwm/scripts
PY=/home/uservutl/envs/semcom-a/bin/python; P=${1:-14}; F=$O/post; ST=$F/status.log
mkdir -p $F $O/logs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1
cd $R/swarmbridge/experiments/swarmwm/w0
say() { echo "$(date '+%F %T') $*" >> $ST; }
COMMON="$W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt"
OFFS="1 2 4 5 7 8 10 11"

say "waiting for chain_done"
until [ -f $O/logs/chain_done.txt ]; do sleep 120; done
say "chain done"

arms_from_thr() {   # all rules x 5 thresholds
  $PY -I -c "
import json; t=json.load(open('$O/thresholds.json'))['thresholds']
print(' '.join(f'a5-{k}-T'+('%.5g'%v).replace('-','n')+'-Rc0.1' for k in t if not k.startswith('_') for v in t[k]))"
}
closed_loop() {     # $1 = tag
  say "closed loop $1 start"
  ARMS="O-OBJT-Rc0.1 $(arms_from_thr)"
  echo "$ARMS" > $F/arms_$1.txt
  PLAN_OUT=$O/closed_actions_$1 COV2_SCENE_STRIDE=12 COV2_SCENE_OFFSET=0 PLAN_VALID=$R/runs/swarmwm/planning3/validity.json \
    $PY -I planning3.py $COMMON $O/closed_$1.json --max_scenes 12 --procs $P --nboot 200 \
    --dump $W/a5/closed_$1.pkl.gz --arms $ARMS > $O/logs/closed_$1.log 2>&1 && touch $F/closed_$1.done
  say "closed loop $1 exit $?"
}

if [ ! -f $F/analyse1.done ]; then
  say "analyse round1 start"
  $PY -I a5_analyse.py --stage all --procs $P > $O/logs/analyse_round1.log 2>&1 && cp $O/offline.json $O/offline_round1.json && touch $F/analyse1.done
  say "analyse round1 exit $?"
fi
if [ ! -f $F/policy1.done ]; then
  $PY -I a5policy.py > $O/logs/policy_round1.log 2>&1 && cp $O/thresholds.json $O/thresholds_round1.json \
    && rm -rf $W/a5/models_round1 && cp -r $W/a5/models $W/a5/models_round1 && touch $F/policy1.done
  say "policy round1 exit $?"
fi
[ -f $F/closed_round1.done ] || closed_loop round1

if [ ! -f $F/oracle.done ]; then
  SOP=$($PY -I -c "import numpy as np; print(float(np.load('$W/a5/labels.npz')['s_op']))")
  say "oracle start s_op=$SOP"
  A5_SOP=$SOP PLAN_OUT=$O/oracle COV2_SCENE_STRIDE=12 COV2_SCENE_OFFSET=0 PLAN_VALID=$R/runs/swarmwm/planning3/validity.json \
    $PY -I a5oracle.py $COMMON $O/oracle_design.json --max_scenes 12 --procs $P --nboot 200 \
    --dump $W/a5/oracle_design.pkl.gz --arms ocl-Ln1-Rc0.1 ocl-L0-Rc0.1 ocl-L2-Rc0.1 ocl-L4-Rc0.1 ocl-L8-Rc0.1 ocl-L16-Rc0.1 \
    > $O/logs/oracle_design.log 2>&1 && touch $F/oracle.done
  say "oracle exit $?"
fi

# aggregation round (one, pre-declared)
MLP=$($PY -I -c "
import json; t=json.load(open('$O/thresholds_round1.json'))['thresholds']['mlp_SC'][2]; print('a5-mlp_SC-T'+('%.5g'%t).replace('-','n')+'-Rc0.1')")
say "aggregation arm $MLP"
for OFF in $OFFS; do
  [ -f $F/agg_log_$OFF.done ] && continue
  A5_MODELS=$W/a5/models_round1 PLAN_OUT=$O/actions COV2_SCENE_STRIDE=12 COV2_SCENE_OFFSET=$OFF PLAN_VALID=$R/runs/swarmwm/planning3/validity.json \
    $PY -I planning3.py $COMMON $O/agglog_off$OFF.json --max_scenes 0 --procs $P --nboot 50 --arms $MLP \
    > $O/logs/agglog_off$OFF.log 2>&1 && touch $F/agg_log_$OFF.done
  say "agg log off $OFF exit $?"
done
for OFF in $OFFS; do
  [ -f $F/agg_pair5_$OFF.done ] && continue
  bash $S/a5_pair5.sh $OFF 0 $P $MLP > $O/logs/pair5_off${OFF}_agg.log 2>&1 && touch $F/agg_pair5_$OFF.done
  say "agg pair5 off $OFF exit $?"
done
if [ ! -f $F/analyse2.done ]; then
  $PY -I a5_analyse.py --stage all --procs $P > $O/logs/analyse_round2.log 2>&1 && cp $O/offline.json $O/offline_round2.json && touch $F/analyse2.done
  say "analyse round2 exit $?"
fi
if [ ! -f $F/policy2.done ]; then
  $PY -I a5policy.py > $O/logs/policy_round2.log 2>&1 && cp $O/thresholds.json $O/thresholds_round2.json && touch $F/policy2.done
  say "policy round2 exit $?"
fi
[ -f $F/closed_round2.done ] || closed_loop round2
say "A5 POST DONE"
