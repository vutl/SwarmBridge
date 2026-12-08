#!/bin/bash
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm/w0; L=$R/runs/swarmwm/logs
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w0/train_fleet.py $W/fleet_train_m0.npz $W/fleet_val_m0.npz $W/run_fleet_s1 --seeds 1 --arms own fleet-d0 fleet-d0-ctx fleet-d1 --threads 6 > $L/w0x_seed1.log 2>&1
echo "exit $?" >> $L/w0x_seed1.log
cp $W/run_fleet_s1/fleet_results.json $R/runs/swarmwm/w0/fleet_results_s1.json
