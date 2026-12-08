#!/bin/bash
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm/w0
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w0/linear_baselines.py $W/tracks_train_m0.npz $W/tracks_val_m0.npz $R/runs/swarmwm/w0/w0_linear.json > $R/runs/swarmwm/logs/w0_linear.log 2>&1
echo "exit $?" >> $R/runs/swarmwm/logs/w0_linear.log
