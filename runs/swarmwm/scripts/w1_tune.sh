#!/bin/bash
# G-W2 step 1: tune max_miss per arm on TRAIN scenes (35-scene subset, all 5 UAVs), pooled AMOTA; 3 processes
R=/mnt/c/Users/USER/Documents/SwarmBridge
W=/home/uservutl/work/swarmwm/w1
O=$R/runs/swarmwm/w1
PY="/home/uservutl/envs/semcom-a/bin/python -I -W ignore $R/swarmbridge/experiments/swarmwm/w1/run_w1.py"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY tune $W/gt_train.pkl /home/uservutl/work/swarmwm/det_train $O/tune_p1.json --arms W1-0d W1-0 W1-1 > $W/tune_p1.log 2>&1 &
$PY tune $W/gt_train.pkl /home/uservutl/work/swarmwm/det_train $O/tune_p2.json --arms W1-2 W1-3 W1-3L > $W/tune_p2.log 2>&1 &
$PY tune $W/gt_train.pkl /home/uservutl/work/swarmwm/det_train $O/tune_p3.json --arms W1-4 W1-5 > $W/tune_p3.log 2>&1 &
wait
cat $W/tune_p1.log $W/tune_p2.log $W/tune_p3.log | grep -E "TUNE|CHOSEN|Error|Trace|ms/frame"
/home/uservutl/envs/semcom-a/bin/python -I - <<PY
import json
c, conf, lat = {}, {}, {}
for k in (1, 2, 3):
    d = json.load(open("$O/tune_p%d.json" % k))
    c.update(d["chosen"]); conf.update(d["conf"]); lat.update(d["latency"])
    calib = d.get("calib") or {}
    if calib: cal = calib
json.dump({"chosen": c, "conf": conf, "latency": lat, "scenes": d["scenes"]}, open("$O/tune_train.json", "w"), indent=1)
print("MERGED", c)
PY
echo "exit $?"
