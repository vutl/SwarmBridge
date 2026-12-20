#!/bin/bash
# Receiver-belief chain (receiver-belief.md): wait for the features, offline OOF analysis, final models + thresholds,
# closed loop on the 12 design scenes (offset 0) and the 35 A5-out-of-fold scenes (offsets 3,6,9), matched-rate analysis
# against the existing planner baselines (p3base/p3a2 dumps on design, gen_oof dump on 3,6,9). Resumable (flags).
# usage: rxb_closed.sh [procs]
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/rxb
PY=/home/uservutl/envs/semcom-a/bin/python; P=${1:-4}; F=$O/flags; ST=$O/status.log
mkdir -p $F $O/logs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=4 COV2_SCENE_STRIDE=12
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json RXB_OUT=$W/rxb/feats RXB_MODELS=$W/rxb/models
cd $R/swarmbridge/experiments/swarmwm/w0
say() { echo "$(date '+%F %T') $*" >> $ST; }
COMMON="$W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt"
say "waiting for features (93 npz and no feature worker running)"
until [ "$(ls $W/rxb/feats/rxb_scene_*.npz 2>/dev/null | wc -l)" -ge 93 ] && ! pgrep -f "rxbelief.py feats" > /dev/null; do sleep 120; done
if [ ! -f $F/offline.done ]; then
  say "offline start"; $PY -I rxb_analyse.py > $O/logs/offline.log 2>&1 && touch $F/offline.done; say "offline exit $?"
fi
if [ ! -f $F/train.done ]; then
  say "train start"; $PY -I rxb_policy.py train > $O/logs/train.log 2>&1 && touch $F/train.done; say "train exit $?"
fi
ARMS=$($PY -I -c "
import json; t=json.load(open('$O/thresholds.json'))['thresholds']
print(' '.join(f'a5-rxb_{k}-T'+('%.5g'%v).replace('-','n')+'-Rc0.1' for k in t if not k.startswith('_') for v in t[k] if v is not None))")
echo "$ARMS" > $O/arms.txt
export A5_THREADS=1
run() {   # $1 tag, $2 offsets
  say "$1 start ($(echo $ARMS | wc -w) arms)"
  COV2_SCENE_OFFSETS=$2 PLAN_OUT=$O/actions_$1 $PY -I planning3.py $COMMON $O/closed_$1.json --max_scenes 0 --procs $P \
    --nboot 200 --dump $W/rxb/closed_$1.pkl.gz --arms $ARMS > $O/logs/closed_$1.log 2>&1 && touch $F/$1.done
  say "$1 exit $?"
}
[ -f $F/design.done ] || run design 0
[ -f $F/oof.done ] || run oof 3,6,9
say "CLOSED DONE"
[ -f $F/oof.done ] && for t in design oof; do bash $R/runs/swarmwm/scripts/rxb_matched.sh $t; done
say "MATCHED DONE"
