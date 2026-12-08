#!/bin/bash
# W0 uncertainty study stage 2 (GPU, under the SwarmBridge GPU lock): causal-bias diagnostics on the main checkpoints,
# then leave-one-town-out calibration for lap1 and the best-NLL alternative (gmix3)
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm/w0; LG=$R/runs/swarmwm/logs
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/home/uservutl/envs/semcom-a/bin/python
U=$R/swarmbridge/experiments/swarmwm/w0/uncertainty.py
$PY -I $U diag $W/tracks_train_m0.npz $W/tracks_val_m0.npz /home/uservutl/data/uav3d/v1.0 $W/run_w0u --kinds lap1 gmix3 --seeds 0 1 > $LG/w0u_diag.log 2>&1
echo "exit $?" >> $LG/w0u_diag.log
cp $W/run_w0u/w0u_diag.json $R/runs/swarmwm/w0/w0u_diag.json
$PY -I $U loto $W/tracks_train_m0.npz $W/tracks_val_m0.npz /home/uservutl/data/uav3d/v1.0 $W/run_w0u --kinds lap1 gmix3 --seeds 0 1 > $LG/w0u_loto.log 2>&1
rc=$?
cp $W/run_w0u/w0u_loto.json $R/runs/swarmwm/w0/w0u_loto.json
echo "exit $rc" >> $LG/w0u_loto.log
