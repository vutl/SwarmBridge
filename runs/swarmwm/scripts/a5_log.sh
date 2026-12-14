#!/bin/bash
# A5 behaviour logging (prereg 2026-12-15_cisdm/a5-prereg.md 2b): planner-v3 harness on TRAIN scenes at one offset.
# usage: a5_log.sh <offset> <max_scenes> <procs> <arms...>
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/a5
OFF=$1; M=$2; P=$3; shift 3
mkdir -p $O/actions $O/logs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PLAN_OUT=$O/actions COV2_SCENE_STRIDE=12 COV2_SCENE_OFFSET=$OFF
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w0/planning3.py $W/det_train \
  $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 \
  $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt $O/log_off$OFF.json --max_scenes $M --procs $P --nboot 50 \
  --arms "$@"
