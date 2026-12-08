#!/bin/bash
# W0 uncertainty study: CPU smoke test on a few scenes (functional check only)
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm/w0; LG=$R/runs/swarmwm/logs
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 W0U_DEV=cpu
PY=/home/uservutl/envs/semcom-a/bin/python
$PY -I $R/swarmbridge/experiments/swarmwm/w0/uncertainty.py main $W/tracks_train_m0.npz $W/tracks_val_m0.npz /home/uservutl/data/uav3d/v1.0 $W/smoke_w0u --kinds lap1 stu1 gmix2 mtp2 --seeds 0 --epochs 1 --smoke > $LG/w0u_smoke.log 2>&1
echo "exit $?" >> $LG/w0u_smoke.log
