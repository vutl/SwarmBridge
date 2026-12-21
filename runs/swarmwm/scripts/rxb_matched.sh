#!/bin/bash
# Receiver-belief matched-rate analysis (receiver-belief.md s5). usage: rxb_matched.sh design|oof
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/rxb; TAG=$1
PY=/home/uservutl/envs/semcom-a/bin/python
if [ "$TAG" = design ]; then
  LOAD=$W/w0/planning3_p3base.pkl.gz,$W/w0/planning3_p3a2.pkl.gz,$W/rxb/closed_design.pkl.gz; OFFS=0; NS=0
  BJ="$R/runs/swarmwm/planning3/p3base.json $R/runs/swarmwm/planning3/p3a2.json"
else
  LOAD=$W/a5/gen_oof.pkl.gz,$W/rxb/closed_oof.pkl.gz; OFFS=3,6,9; NS=0
  BJ="$R/runs/swarmwm/a5/gen_oof.json"
fi
A=$($PY -I -c "
import json, sys
a = list(json.load(open('$O/closed_$TAG.json'))['arms'])
for p in sys.argv[1:]:
    b = json.load(open(p))['arms']
    a += [k for k in b if (k.startswith(('q3u-', 'q3uc-')) and k.endswith('-Rc0.1')) or (k.startswith('greedy-objt-L') and k.endswith('-Rc0.1-Osn7'))]
print(' '.join(dict.fromkeys(a)))" $BJ)
SG=""   # geometry-only rule SG (21/12 review, rxb_sg.sh): included when its closed-loop run exists
if [ -f $O/closed_sg_$TAG.json ] && [ -f $W/rxb/closed_sg_$TAG.pkl.gz ]; then
  LOAD=$LOAD,$W/rxb/closed_sg_$TAG.pkl.gz
  A="$A $($PY -I -c "import json; print(' '.join(json.load(open('$O/closed_sg_$TAG.json'))['arms']))")"; SG=SG
fi
G=greedy-objt-Rc0.1-Osn7; Q=q3u-Rc0.1; X=a5-rxb
export PLAN_MATCHED="$X-SAB-Rc0.1:$X-S-Rc0.1,$X-SLB-Rc0.1:$X-S-Rc0.1,$X-SL-Rc0.1:$X-S-Rc0.1,$X-SC-Rc0.1:$X-S-Rc0.1"
for fb in 1c 2c 4c 1f 2f 4f; do PLAN_MATCHED="$PLAN_MATCHED,$X-SFB$fb-Rc0.1:$X-S-Rc0.1"; done
for a in S SL SAB SLB SC; do PLAN_MATCHED="$PLAN_MATCHED,$X-$a-Rc0.1:$G,$X-$a-Rc0.1:$Q"; done
PLAN_MATCHED="$PLAN_MATCHED,$X-SC-Rc0.1:$X-SAB-Rc0.1,$X-SC-Rc0.1:$X-SLB-Rc0.1"
[ -n "$SG" ] && PLAN_MATCHED="$PLAN_MATCHED,$X-SG-Rc0.1:$X-S-Rc0.1,$X-SAB-Rc0.1:$X-SG-Rc0.1,$X-SC-Rc0.1:$X-SG-Rc0.1,$X-SG-Rc0.1:$G,$X-SG-Rc0.1:$Q"
export PLAN_MATCHED=$(echo $PLAN_MATCHED | sed 's/a5-rxb-/a5-rxb_/g')
export PLAN_LOAD=$LOAD PLAN_RATES=0.05,0.08,0.10,0.12,0.15 PLAN_NBOOT=1000 OMP_NUM_THREADS=1 COV2_SCENE_STRIDE=12
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json
export COV2_SCENE_OFFSETS=$OFFS
$PY -I $R/swarmbridge/experiments/swarmwm/w0/plan2_analyse.py $W/det_train \
  $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 \
  $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt $O/matched_$TAG.json --max_scenes $NS --procs 1 --nboot 1000 \
  --load $PLAN_LOAD --arms $A > $O/logs/matched_$TAG.log 2>&1
echo "matched $TAG exit $?" >> $O/status.log
