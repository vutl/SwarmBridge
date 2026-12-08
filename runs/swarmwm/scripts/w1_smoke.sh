#!/bin/bash
# G-W2 smoke: 3 val scenes, all UAVs, few arms, timing
R=/mnt/c/Users/USER/Documents/SwarmBridge
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/home/uservutl/envs/semcom-a/bin/python -I -W ignore $R/swarmbridge/experiments/swarmwm/w1/run_w1.py val /home/uservutl/work/swarmwm/w1/gt_val.pkl /home/uservutl/work/swarmwm/det_val /home/uservutl/work/swarmwm/w1/smoke_val.json --arms W1-0 W1-2 W1-3 --max_miss 2 --max_scenes 3 --nboot 50
echo "exit $?"
