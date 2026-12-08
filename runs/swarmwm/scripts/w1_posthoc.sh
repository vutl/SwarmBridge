#!/bin/bash
# G-W2 post-hoc on val: fixed-threshold AMOTA bootstrap, threshold-free counts, coasting diagnostics, seed-1 check
# usage: w1_posthoc.sh smoke | run      (run = 2 processes)
R=/mnt/c/Users/USER/Documents/SwarmBridge
W=/home/uservutl/work/swarmwm/w1
O=$R/runs/swarmwm/w1
PY="/home/uservutl/envs/semcom-a/bin/python -I -W ignore $R/swarmbridge/experiments/swarmwm/w1/posthoc_w1.py $W/gt_val.pkl /home/uservutl/work/swarmwm/det_val"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ "$1" = smoke ]; then
  $PY $W/posthoc_smoke.json --max_scenes 2 --nboot 50 --confs W1-0@mm2 W1-5@mm2@s1
else
  $PY $O/posthoc_p1.json --confs W1-0@mm1 W1-0@mm2 W1-0@mm6 W1-0d@mm1 W1-0d@mm2 W1-0d@mm6 W1-1@mm1 W1-1@mm2 W1-1@mm6 W1-2@mm1 W1-2@mm2 W1-2@mm6 W1-2@mm1@s1 W1-3L@mm1 W1-3L@mm2 W1-3L@mm6 > $W/posthoc_p1.log 2>&1 &
  $PY $O/posthoc_p2.json --confs W1-0@mm1 W1-0@mm2 W1-0@mm6 W1-3@mm1 W1-3@mm2 W1-3@mm6 W1-4@mm1 W1-4@mm2 W1-4@mm6 W1-5@mm1 W1-5@mm2 W1-5@mm6 W1-3@mm2@s1 W1-5@mm2@s1 > $W/posthoc_p2.log 2>&1 &
  wait
  grep -hE "AMOTA|BOOT|Trace|Error|done" $W/posthoc_p1.log $W/posthoc_p2.log
fi
echo "exit $?"
