#!/bin/bash
# Early report of the PRM scaling curve: as soon as the "scale" fit group is finished, run prm_scale.py offline on it (the
# leave-one-row / town / random-CV splits are still missing then and are reported as such). prm2_scale.sh repeats the stage at
# the end with all groups and overwrites the file.
R=/mnt/c/Users/USER/Documents/SwarmBridge; O=$R/runs/swarmwm/prm/v2/scale; F=$O/flags
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $R/swarmbridge/experiments/swarmwm/w0
until [ -f $F/fit_scale.done ]; do sleep 300; done
[ -f $F/offline.done ] || /home/uservutl/envs/semcom-a/bin/python -I prm_scale.py offline --nboot 1000 > $O/logs/offline_early.log 2>&1
echo "$(date '+%F %T') offline (scale group only) exit $?" >> $O/status.log; touch $F/offline_early.done
