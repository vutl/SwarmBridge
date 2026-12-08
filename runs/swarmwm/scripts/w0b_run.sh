#!/bin/bash
# W0 round 2: relational controls + calibration on reserved train scenes (GPU, under the SwarmBridge GPU lock)
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm/w0; L=$R/runs/swarmwm/logs
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w0/train_w0b.py $W/tracks_train_m0.npz $W/tracks_val_m0.npz $W/run_w0b --seeds 0 1 > $L/w0b.log 2>&1
echo "exit $?" >> $L/w0b.log
cp $W/run_w0b/w0b_results.json $R/runs/swarmwm/w0/w0b_results.json
