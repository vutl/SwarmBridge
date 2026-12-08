#!/bin/bash
R=/mnt/c/Users/USER/Documents/SwarmBridge
bash $R/runs/swarmwm/scripts/w0_tracks.sh val 0 > /home/uservutl/work/swarmwm/w0/build_val.log 2>&1 &
bash $R/runs/swarmwm/scripts/w0_tracks.sh train 0 > /home/uservutl/work/swarmwm/w0/build_train.log 2>&1 &
wait
tail -2 /home/uservutl/work/swarmwm/w0/build_val.log /home/uservutl/work/swarmwm/w0/build_train.log
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w0/eval_kf.py /home/uservutl/work/swarmwm/w0/tracks_val_m0.npz /home/uservutl/work/swarmwm/w0/tracks_train_m0.npz
