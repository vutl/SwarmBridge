#!/bin/bash
# W0-X cross-UAV context test: waits for the fleet datasets, then trains the OBJ-T arms (seed 0).
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm/w0; L=$R/runs/swarmwm/logs
until grep -q "^exit" $L/w0x_build_train.log 2>/dev/null; do sleep 30; done
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w0/train_fleet.py $W/fleet_train_m0.npz $W/fleet_val_m0.npz $W/run_fleet --seeds 0 --threads 6 > $L/w0x_train.log 2>&1
echo "exit $?" >> $L/w0x_train.log
cp $W/run_fleet/fleet_results.json $R/runs/swarmwm/w0/fleet_results.json
