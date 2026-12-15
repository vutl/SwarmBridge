#!/bin/bash
# A5 matched-rate analysis (prereg s6): closed-loop round <tag> + O-closed + planner-v3 baselines (p3base, p3a2) on the
# 12 design scenes; interpolation at common rates, scene bootstrap. usage: a5_matched.sh <tag> -> a5/matched_<tag>.json
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/a5; TAG=${1:-round1}
A=$(/home/uservutl/envs/semcom-a/bin/python -I -c "
import json
a=list(json.load(open('$O/closed_$TAG.json'))['arms'])+list(json.load(open('$O/oracle_design.json'))['arms'])
b=json.load(open('$R/runs/swarmwm/planning3/p3base.json'))['arms']; c=json.load(open('$R/runs/swarmwm/planning3/p3a2.json'))['arms']
a+=[k for k in b if k.startswith(('q3u-','q3uc-')) and k.endswith('-Rc0.1')]+[k for k in c if k.startswith('greedy-objt-L') and k.endswith('-Rc0.1-Osn7')]
print(' '.join(dict.fromkeys(a)))")
G=greedy-objt-Rc0.1-Osn7; Q=q3u-Rc0.1; QC=q3uc-Rc0.1; GB=a5-gbdt_SC-Rc0.1; MC=a5-mlp_SC-Rc0.1; MS=a5-mlp_S-Rc0.1; AL=a5-analytic_lifetime-Rc0.1; OC=ocl-Rc0.1
export PLAN_MATCHED="$GB:$G,$MC:$G,$MS:$G,$GB:$Q,$MC:$Q,$GB:$QC,$MC:$MS,$GB:$MC,$GB:$AL,$AL:$Q,$G:$Q,$OC:$G,$OC:$GB,a5-r_only-Rc0.1:$Q"
export PLAN_LOAD=$W/w0/planning3_p3base.pkl.gz,$W/w0/planning3_p3a2.pkl.gz,$W/a5/oracle_design.pkl.gz,$W/a5/closed_$TAG.pkl.gz
export PLAN_RATES=0.05,0.08,0.10,0.12,0.15 PLAN_NBOOT=1000 OMP_NUM_THREADS=1 COV2_SCENE_STRIDE=12 COV2_SCENE_OFFSET=0
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w0/plan2_analyse.py $W/det_train \
  $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 \
  $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt $O/matched_$TAG.json --max_scenes 12 --procs 1 --nboot 1000 \
  --load $PLAN_LOAD --arms $A
