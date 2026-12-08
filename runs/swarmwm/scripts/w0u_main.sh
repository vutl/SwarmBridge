#!/bin/bash
# W0 uncertainty study, main arms (GPU, under the SwarmBridge GPU lock): 120 fit / 20 reserved train scenes, eval on val
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm/w0; LG=$R/runs/swarmwm/logs
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/home/uservutl/envs/semcom-a/bin/python
$PY -I $R/swarmbridge/experiments/swarmwm/w0/uncertainty.py main $W/tracks_train_m0.npz $W/tracks_val_m0.npz /home/uservutl/data/uav3d/v1.0 $W/run_w0u --kinds lap1 gau1 stu1 lmix2 lmix3 gmix2 gmix3 mtp1 mtp3 --seeds 0 1 > $LG/w0u_main.log 2>&1
rc=$?
cp $W/run_w0u/w0u_main.json $R/runs/swarmwm/w0/w0u_main.json
echo "exit $rc" >> $LG/w0u_main.log
