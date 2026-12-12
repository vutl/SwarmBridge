#!/bin/bash
# matched-rate analysis of planner v2 p2a dump (train scenes). usage: PLAN_RATES=.. plan2_analyse.sh <tag> <max_scenes> <stride>
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/planning2
TAG=$1; M=$2; STRIDE=$3
A="O-OBJT q3u-T0 q3u-T9.21 q3u-T25 q3u-T100 q3uc-T9.21 q3uc-T25"
A="$A greedy-objt-L0 greedy-objt-L0.0003 greedy-objt-L0.001"
A="$A roll-objt-H3-L0 roll-objt-H5-L0 roll-objt-H10-L0 roll-objt-H3-L0.0003 roll-objt-H3-L0.001"
A="$A roll-cv-H3-L0 roll-future_obs-H3-L0 roll-future_both-H3-L0 beam-objt-H3-W2-L0 beam-objt-H3-W8-L0"
A="${PLAN_ARMS:-$A}"     # override arms; PLAN_LOAD = comma-separated dumps (later override earlier)
export OMP_NUM_THREADS=1 COV2_SCENE_STRIDE=$STRIDE PLAN_NBOOT=${PLAN_NBOOT:-1000}
export PLAN_MATCHED="${PLAN_MATCHED_OVR:-roll-objt-H3:greedy-objt,roll-objt-H3:q3u,greedy-objt:q3u,q3uc:q3u,roll-objt-H5:roll-objt-H3,roll-objt-H10:roll-objt-H3,roll-cv-H3:roll-objt-H3,roll-future_obs-H3:roll-objt-H3,roll-future_both-H3:roll-objt-H3,beam-objt-H3-W8:beam-objt-H3-W2,beam-objt-H3-W2:roll-objt-H3}"
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w0/plan2_analyse.py $W/det_train \
  $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 \
  $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt $O/${TAG}_matched.json --max_scenes $M --procs 1 --nboot ${PLAN_NBOOT} \
  --load ${PLAN_LOAD:-$W/w0/planning2_$TAG.pkl.gz} --arms $A
