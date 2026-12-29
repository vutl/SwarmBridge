#!/bin/bash
# Effect of the operating score of the count and scalar labels, 5-fold CV of the 93 scenes: frozen value against the value of the training
# folds (prm_align.py offline_sop -> prm/objective/align_offline93_sop.json; predictive-receiver-model.md s10.11). usage: prm_sop_audit.sh [procs=2]
R=/mnt/c/Users/USER/Documents/SwarmBridge; O=$R/runs/swarmwm/prm/v2n
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $R/swarmbridge/experiments/swarmwm/w0
echo "$(date '+%F %T') sop: start" >> $O/status.log
/home/uservutl/envs/semcom-a/bin/python -I prm_align.py offline_sop --procs ${1:-2} > $O/logs/sop93.log 2>&1; echo "$(date '+%F %T') sop: exit $?" >> $O/status.log
