#!/bin/bash
# usage: cov2_run.sh <max_scenes> <out json> [extra args]
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm
M=$1; O=$2; shift 2
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w0/coverage2.py $W/det_val \
  $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_val.npz /home/uservutl/data/uav3d/v1.0 \
  $W/w0/tracks_train_m0.npz ${MODEL:-$W/w0/run1/objt_s0.pt} $O --max_scenes $M "$@"
