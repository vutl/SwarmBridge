#!/bin/bash
R=/mnt/c/Users/USER/Documents/SwarmBridge
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/data/uav3d_windows.py /home/uservutl/data/uav3d/v1.0 $R/runs/swarmwm/uav3d_v1_manifest.json $R/runs/swarmwm/data_audit/windows.json > /dev/null 2> $R/runs/swarmwm/data_audit/windows.err
echo rc $?
