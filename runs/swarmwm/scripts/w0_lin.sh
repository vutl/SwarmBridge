#!/bin/bash
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm/w0
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w0/train_w0.py $W/tracks_train_m0.npz $W/tracks_val_m0.npz $W/run_lin --epochs 8 --seeds 0 1 --arms lin --threads 2 > $R/runs/swarmwm/logs/w0_lin.log 2>&1
echo "exit $?" >> $R/runs/swarmwm/logs/w0_lin.log
cp $W/run_lin/w0_results.json $R/runs/swarmwm/w0/w0_results_lin.json
