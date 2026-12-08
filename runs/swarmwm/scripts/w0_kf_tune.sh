#!/bin/bash
R=/mnt/c/Users/USER/Documents/SwarmBridge
W=/home/uservutl/work/swarmwm/w0/tune; mkdir -p $W
P=/home/uservutl/envs/semcom-a/bin/python
run() { $P -I $R/swarmbridge/experiments/swarmwm/w0/tracks.py /home/uservutl/work/swarmwm/det_train train \
  $R/runs/swarmwm/data_audit/timebase_trainval.json /home/uservutl/work/swarmwm/gt/gt_tracks_train.npz \
  /home/uservutl/data/uav3d/v1.0 $W/q$1_r$2.npz --max_scenes 20 --q $1 --r $2 > $W/q$1_r$2.log 2>&1; }
for q in 0.5 1.5 3; do for r in 0.4 0.8 1.4; do run $q $r & done; wait; done
$P -I $R/swarmbridge/experiments/swarmwm/w0/eval_kf.py $W/q*_r*.npz
