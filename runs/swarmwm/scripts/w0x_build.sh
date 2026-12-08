#!/bin/bash
# usage: w0x_build.sh <split> <max_scenes>
R=/mnt/c/Users/USER/Documents/SwarmBridge
S=$1; M=$2
if [ "$S" = val ]; then D=/home/uservutl/work/swarmwm/det_val; else D=/home/uservutl/work/swarmwm/det_train; fi
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w0/tracks_fleet.py $D $S \
  $R/runs/swarmwm/data_audit/timebase_trainval.json /home/uservutl/work/swarmwm/gt/gt_tracks_$S.npz \
  /home/uservutl/data/uav3d/v1.0 /home/uservutl/work/swarmwm/w0/fleet_${S}_m$M.npz --max_scenes $M
