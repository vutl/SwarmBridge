#!/bin/bash
# G-W2 harness tests (tracker equivalence with W0, evaluator sanity, step tables, coasting-only change)
R=/mnt/c/Users/USER/Documents/SwarmBridge
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w1/test_w1.py /home/uservutl/work/swarmwm/w1/gt_val.pkl /home/uservutl/work/swarmwm/det_val $R/runs/swarmwm/data_audit/timebase_trainval.json
echo "exit $?"
