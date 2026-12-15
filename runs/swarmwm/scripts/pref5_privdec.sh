#!/bin/bash
# PRef privileged current-state decomposition {F, v, w} (16/12 external review). Waits for the mcvar stage, then runs
# 7 subset arms x 44 points x 5 blocks (seeds 18M, stream 31, M 256; C0 from the main stage) and the analysis.
R=/mnt/c/Users/USER/Documents/SwarmBridge; D=$R/runs/swarmwm/a1/pref5; PY=/home/uservutl/envs/semcom-a/bin/python
P=${1:-14}; ST=$D/post_status.log
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $R/swarmbridge/experiments/swarmwm/a1
until grep -q "PREF POST DONE" $ST; do sleep 120; done
echo "$(date '+%F %T') privdec start" >> $ST
$PY -I pref5_plan.py --stage privdec --procs $P --resume >> $D/logs/plan_privdec.log 2>&1
echo "$(date '+%F %T') privdec exit $?" >> $ST
$PY -I pref5_plan_analyse.py privdec > $D/logs/plan_privdec_analysis.log 2>&1
echo "$(date '+%F %T') privdec analysis exit $?" >> $ST
touch $R/runs/swarmwm/a5/post/privdec.flag
