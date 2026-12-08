#!/bin/bash
# H-A3 headroom test with the W0-lite GRU (seed 0); waits until the model file exists.
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm/w0
while [ ! -f $W/run1/gru_s0.pt ]; do sleep 30; done
sleep 5
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w0/ha3.py $W/tracks_train_m0.npz $W/tracks_val_m0.npz $W/run1/gru_s0.pt gru $R/runs/swarmwm/w0/ha3_gru_s0.json > $R/runs/swarmwm/logs/ha3.log 2>&1
echo "exit $?" >> $R/runs/swarmwm/logs/ha3.log
