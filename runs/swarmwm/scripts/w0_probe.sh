#!/bin/bash
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm/w0
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w0/probe_nb.py $W/tracks_train_m0.npz $W/tracks_val_m0.npz $W/run1/objt_s0.pt $R/runs/swarmwm/w0/probe_nb_objt_s0.json > $R/runs/swarmwm/logs/w0_probe.log 2>&1
echo "exit $?" >> $R/runs/swarmwm/logs/w0_probe.log
