#!/bin/bash
# waits for ext_compare.sh, then runs the s8e supplement (in-flight-aware privileged Bayes on the 12 delay points)
R=/mnt/c/Users/USER/Documents/SwarmBridge; O=$R/runs/swarmwm/ext; PY=/home/uservutl/envs/semcom-a/bin/python
until grep -q "EXT DONE" $O/status.log; do sleep 60; done
cd $R/swarmbridge/experiments/swarmwm/ext
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
$PY -I compare.py supp $O/compare.jsonl $O/compare_supp.jsonl 3 >> $O/compare.log 2>&1
echo "$(date '+%F %T') supp exit $? SUPP DONE" >> $O/status.log
