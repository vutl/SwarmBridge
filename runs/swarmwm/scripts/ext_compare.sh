#!/bin/bash
# external benchmark, first communication-policy comparison (external-benchmark.md s8). Resumable.
R=/mnt/c/Users/USER/Documents/SwarmBridge; O=$R/runs/swarmwm/ext; PY=/home/uservutl/envs/semcom-a/bin/python
mkdir -p $O; cd $R/swarmbridge/experiments/swarmwm/ext
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "$(date '+%F %T') start" >> $O/status.log
$PY -I compare.py run $O/compare.jsonl ${1:-3} >> $O/compare.log 2>&1
echo "$(date '+%F %T') run exit $?" >> $O/status.log
$PY -I compare.py analyse $O/compare.jsonl $O/compare_summary.json > $O/compare_summary.txt 2>&1
echo "$(date '+%F %T') analyse exit $? EXT DONE" >> $O/status.log
