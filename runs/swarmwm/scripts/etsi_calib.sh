#!/bin/bash
# Threshold grid of the ETSI-style rule from its send rate on nine A5 training scenes (offset 1; no evaluation scene) -> runs/swarmwm/etsi/thresholds.json
# usage: etsi_calib.sh [procs=3]   (launch hidden)
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; PY=/home/uservutl/envs/semcom-a/bin/python
O=$R/runs/swarmwm/etsi; mkdir -p $O/logs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1 PLAN_VALID=$R/runs/swarmwm/planning3/validity.json
export COV2_SCENE_STRIDE=12 COV2_SCENE_OFFSETS=1 ETSI_PROCS=${1:-3}
cd $R/swarmbridge/experiments/swarmwm/w0
$PY -I etsi_rule.py $O/thresholds.json $W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json \
  $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt /dev/null --max_scenes 9 --procs 1 > $O/logs/calib.log 2>&1
echo "exit $?" >> $O/logs/calib.log
