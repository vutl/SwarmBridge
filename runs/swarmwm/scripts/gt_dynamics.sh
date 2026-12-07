#!/bin/bash
R=/mnt/c/Users/USER/Documents/SwarmBridge
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/data/uav3d_gt_dynamics.py /home/uservutl/data/uav3d/v1.0 $R/runs/swarmwm/uav3d_v1_manifest.json /home/uservutl/work/swarmwm/gt $R/runs/swarmwm/data_audit/gt_dynamics.json > $R/runs/swarmwm/data_audit/gt_dynamics.log 2>&1
echo rc $?
