#!/bin/bash
# usage: w0_tracks.sh <split> <max_scenes> [extra args]
R=/mnt/c/Users/USER/Documents/SwarmBridge
S=$1; M=$2; shift 2
if [ "$S" = val ]; then D=/home/uservutl/work/swarmwm/det_val; else D=/home/uservutl/work/swarmwm/det_train; fi
mkdir -p /home/uservutl/work/swarmwm/w0
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w0/tracks.py $D $S \
  $R/runs/swarmwm/data_audit/timebase_trainval.json /home/uservutl/work/swarmwm/gt/gt_tracks_$S.npz \
  /home/uservutl/data/uav3d/v1.0 /home/uservutl/work/swarmwm/w0/tracks_${S}_m$M.npz --max_scenes $M "$@"
