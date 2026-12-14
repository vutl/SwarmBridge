#!/bin/bash
# A-D: fit M1 / M2 and evaluate transitions (prereg sections 2 and 4)
cd /mnt/c/Users/USER/Documents/SwarmBridge/swarmbridge/experiments/swarmwm/a1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 FIT_THREADS=4
/home/uservutl/envs/semcom-a/bin/python -I pref5_fit.py --stage all --procs ${1:-4} \
  > /mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/a1/pref5/logs/fit.log 2>&1
