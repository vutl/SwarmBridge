#!/bin/bash
# W0-lite pilot: learned motion predictors vs physical baselines (CPU, 6 threads). Train on train tracks, eval on val.
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm/w0
LOG=$R/runs/swarmwm/logs/w0_train.log
echo "$(date -Is) start" > $LOG
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w0/train_w0.py $W/tracks_train_m0.npz $W/tracks_val_m0.npz $W/run1 --epochs 8 --seeds 0 1 >> $LOG 2>&1
echo "$(date -Is) exit $?" >> $LOG
mkdir -p $R/runs/swarmwm/w0 && cp $W/run1/w0_results.json $R/runs/swarmwm/w0/w0_results_run1.json
