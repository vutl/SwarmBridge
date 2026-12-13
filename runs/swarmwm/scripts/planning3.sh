#!/bin/bash
# planner v3 closed-loop runs on TRAIN scenes (design stage; val only after the design is locked; test untouched)
# usage: planning3.sh <tag> <max_scenes> <stride> <procs> <arms...>   (COV2_SCENE_OFFSET from env, default 0)
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/planning3
TAG=$1; M=$2; STRIDE=$3; P=$4; shift 4
mkdir -p $O
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PLAN_OUT=$O/${TAG}_actions COV2_SCENE_STRIDE=$STRIDE
export PLAN_VALID=$O/validity.json
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w0/planning3.py $W/det_train \
  $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 \
  $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt $O/$TAG.json --max_scenes $M --procs $P --nboot 200 \
  --dump $W/w0/planning3_$TAG.pkl.gz --arms "$@"
