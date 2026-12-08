#!/bin/bash
# G-W2 evaluator validation with the OFFICIAL UAV3D TrackingEval (legacy env, trimmed val DB):
#  (1) GT export from the trimmed DB (compared with the full-DB export), (2) PubTracker pattern of track_run.py on the
#  same thresholded detections, (3) official per-UAV eval of W1-0 / W1-0d / PubTracker (30 val scenes and a 6-scene
#  subset), (4) official pooled eval, (5) fast-evaluator cross-check.
# usage: w1_official.sh <label of the W1 json files, e.g. tuned>
R=/mnt/c/Users/USER/Documents/SwarmBridge
W=/home/uservutl/work/swarmwm/w1
O=$R/runs/swarmwm/w1
LAB=$1
J=$W/json_val
OF="/home/uservutl/envs/uav3d/bin/python -u $R/swarmbridge/experiments/swarmwm/w1/official.py"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UAV3D_ROOT=$W/db_val
cd /home/uservutl/work/uav3d_track
$OF export val $O/scenes_val.txt $W/gt_val_trim.pkl
/home/uservutl/envs/semcom-a/bin/python -I - <<PY
import pickle
a = pickle.load(open("$W/gt_val.pkl", "rb"))["scenes"]; b = pickle.load(open("$W/gt_val_trim.pkl", "rb"))["scenes"]
print("GT trimmed-DB export == full-DB export:", a == b)
PY
P=""; for j in 0 1 2 3 4; do P="$P pub_uav$j=/home/uservutl/work/swarmwm/det_val/agentft$j/results_nusc.json"; done
$OF pub $O/scenes_val.txt $R/runs/swarmwm/data_audit/timebase_trainval.json 0.3 $W/pub $P
E=""; for j in 0 1 2 3 4; do E="$E pub_uav$j=$W/pub/pub_uav$j/tracking_result.json W1-0_uav$j=$J/W1-0_${LAB}_uav$j.json W1-0d_uav$j=$J/W1-0d_${LAB}_uav$j.json"; done
$OF eval $O/scenes_val.txt $W/official_val $E
cp $W/official_val/official_summary.json $O/official_val30.json
E6="pub_uav0=$W/pub/pub_uav0/tracking_result.json W1-0_uav0=$J/W1-0_${LAB}_uav0.json W1-0d_uav0=$J/W1-0d_${LAB}_uav0.json"
$OF eval $O/scenes_val_pub6.txt $W/official_val6 $E6
cp $W/official_val6/official_summary.json $O/official_val6.json
cs() { local s=""; for j in 0 1 2 3 4; do s="$s,$1$j$2"; done; echo ${s:1}; }
$OF pooled $O/scenes_val.txt $O/official_pooled.json W1-0=$(cs $J/W1-0_${LAB}_uav .json) pub=$(cs $W/pub/pub_uav /tracking_result.json)
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w1/xcheck.py $W/gt_val.pkl $O/scenes_val.txt $O/xcheck_val30.json \
  --official $O/official_val30.json --pooled $O/official_pooled.json \
  --runs W1-0=$(cs $J/W1-0_${LAB}_uav .json) W1-0d=$(cs $J/W1-0d_${LAB}_uav .json) pub=$(cs $W/pub/pub_uav /tracking_result.json)
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w1/xcheck.py $W/gt_val.pkl $O/scenes_val_pub6.txt $O/xcheck_val6.json \
  --official $O/official_val6.json --runs W1-0=$J/W1-0_${LAB}_uav0.json W1-0d=$J/W1-0d_${LAB}_uav0.json pub=$W/pub/pub_uav0/tracking_result.json
echo "exit $?"
