#!/bin/bash
# trimmed val-only copy of the UAV3D trainval tables for the official evaluator (low RAM)
R=/mnt/c/Users/USER/Documents/SwarmBridge
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w1/trim_db.py /home/uservutl/data/uav3d/v1.0 $R/runs/swarmwm/w1/scenes_val.txt /home/uservutl/work/swarmwm/w1/db_val
echo "exit $?"
