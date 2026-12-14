#!/bin/bash
# A-D transition data (prereg 2026-12-15_cisdm/pref-transition-prereg.md section 3); output outside git.
cd /mnt/c/Users/USER/Documents/SwarmBridge/swarmbridge/experiments/swarmwm/a1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/home/uservutl/envs/semcom-a/bin/python -I pref5_data.py --split both --procs ${1:-4} \
  > /mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/a1/pref5/logs/data.log 2>&1
