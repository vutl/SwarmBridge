#!/bin/bash
# planner v3 lifetime data on TRAIN scenes. usage: lifetime.sh <DRIFT|PAIR> <tag> <max_scenes> <stride> <offset> <procs> [src_arm]
# DRIFT: fit set (use an offset disjoint from the evaluation scenes); PAIR: evaluation scenes with logged p2b actions.
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/planning2
MODE=$1; TAG=$2; M=$3; STRIDE=$4; OFF=$5; P=$6; ARM=${7:-greedy-objt-L0}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 COV2_SCENE_STRIDE=$STRIDE COV2_SCENE_OFFSET=$OFF
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json
export LIFE_MODE=$MODE LIFE_OUT=$W/w0/lifetime_$TAG LIFE_SRC=${LIFE_SRC:-$O/p2b_actions} LIFE_ARM=$ARM
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w0/lifetime.py $W/det_train \
  $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 \
  $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt $W/w0/lifetime_$TAG/summary.json --max_scenes $M --procs $P \
  --nboot 1 --arms O-OBJT
