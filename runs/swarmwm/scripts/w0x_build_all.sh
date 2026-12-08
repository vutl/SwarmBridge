#!/bin/bash
R=/mnt/c/Users/USER/Documents/SwarmBridge; L=$R/runs/swarmwm/logs
bash $R/runs/swarmwm/scripts/w0x_build.sh val 0 > $L/w0x_build_val.log 2>&1 &
bash $R/runs/swarmwm/scripts/w0x_build.sh train 0 > $L/w0x_build_train.log 2>&1 &
wait
echo "exit" >> $L/w0x_build_train.log
