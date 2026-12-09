#!/bin/bash
# candidate feature/label logging for learned Q/C heads on TRAIN scenes.
# usage: iswm_log.sh <max_scenes> <out json> <log npz> <procs> <arms...>
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm
M=$1; O=$2; L=$3; P=$4; shift 4
export ISWM_GRID=v2 ISWM_LOG_FRAC=${ISWM_LOG_FRAC:-0.1} COV2_LOG_OUT=$L ISWM_NBOOT=${ISWM_NBOOT:-20}
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w0/iswm.py $W/det_train \
  $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 \
  $W/w0/tracks_train_m0.npz ${MODEL:-$W/w0/run1/objt_s0.pt} $O --max_scenes $M --procs $P --nboot 20 --arms "$@"
