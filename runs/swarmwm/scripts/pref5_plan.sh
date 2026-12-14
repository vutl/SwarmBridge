#!/bin/bash
# A-D planning factorial (prereg section 5); resumable
cd /mnt/c/Users/USER/Documents/SwarmBridge/swarmbridge/experiments/swarmwm/a1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/home/uservutl/envs/semcom-a/bin/python -I pref5_plan.py --stage ${1:-main} --procs ${2:-5} --resume \
  >> /mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/a1/pref5/logs/plan_${1:-main}.log 2>&1
