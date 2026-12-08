#!/bin/bash
# fast-evaluator cross-check against the official per-UAV numbers available so far (parsed from the official log)
R=/mnt/c/Users/USER/Documents/SwarmBridge
W=/home/uservutl/work/swarmwm/w1
O=$R/runs/swarmwm/w1
J=$W/json_val
cs() { local s=""; for j in 0 1 2 3 4; do s="$s,$1$j$2"; done; echo ${s:1}; }
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w1/xcheck.py $W/gt_val.pkl $O/scenes_val.txt $O/xcheck_partial_val30.json \
  --official $O/official_partial_val30.json \
  --runs W1-0=$(cs $J/W1-0_tuned_uav .json) W1-0d=$(cs $J/W1-0d_tuned_uav .json) pub=$(cs $W/pub/pub_uav /tracking_result.json) 2>&1 | grep -v Warn
echo "exit $?"
