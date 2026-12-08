#!/bin/bash
# W0 uncertainty study: leave-one-town-out calibration for lap1 and gmix3 (GPU, under the SwarmBridge GPU lock).
# Relaunch after the empty-bin crash in w0u_stage2.sh (Town10 has no 5 s pairs); finished fold checkpoints are reused.
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm/w0; LG=$R/runs/swarmwm/logs
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/home/uservutl/envs/semcom-a/bin/python
mv $LG/w0u_loto.log $LG/w0u_loto_crash1.log 2>/dev/null
$PY -I $R/swarmbridge/experiments/swarmwm/w0/uncertainty.py loto $W/tracks_train_m0.npz $W/tracks_val_m0.npz /home/uservutl/data/uav3d/v1.0 $W/run_w0u --kinds lap1 gmix3 --seeds 0 1 > $LG/w0u_loto.log 2>&1
rc=$?
cp $W/run_w0u/w0u_loto.json $R/runs/swarmwm/w0/w0u_loto.json
echo "exit $rc" >> $LG/w0u_loto.log
