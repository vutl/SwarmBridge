#!/bin/bash
# smoke of the A5 closed-loop rule arm on smoke labels (1 scene); outputs to /tmp only
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; S=$W/a5/smoke
export A5_OUT=$S A5_CACHE=$S/labels.npz A5_MODELS=$S/models OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 A5_THREADS=1
cd $R/swarmbridge/experiments/swarmwm/w0
cp $R/runs/swarmwm/a5/thresholds.json /tmp/thr_keep.json 2>/dev/null
/home/uservutl/envs/semcom-a/bin/python -I a5policy.py > /tmp/a5pol_smoke.log 2>&1 || { echo TRAIN FAIL; tail -20 /tmp/a5pol_smoke.log; exit 1; }
cp $R/runs/swarmwm/a5/thresholds.json /tmp/thr_smoke.json; rm -f $R/runs/swarmwm/a5/thresholds.json
T1=$(/home/uservutl/envs/semcom-a/bin/python -I -c "import json;t=json.load(open('/tmp/thr_smoke.json'))['thresholds'];print(str(round(t['mlp_SC'][2],4)).replace('-','n'))")
T2=$(/home/uservutl/envs/semcom-a/bin/python -I -c "import json;t=json.load(open('/tmp/thr_smoke.json'))['thresholds'];print(str(round(t['analytic_lifetime'][2],4)).replace('-','n'))")
echo "thr mlp_SC=$T1 analytic=$T2"
export PLAN_OUT=/tmp/a5pol_actions COV2_SCENE_STRIDE=12 COV2_SCENE_OFFSET=0 PLAN_VALID=$R/runs/swarmwm/planning3/validity.json
/home/uservutl/envs/semcom-a/bin/python -I planning3.py $W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json \
  $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt /tmp/a5pol_closed.json \
  --max_scenes 1 --procs 1 --nboot 20 --arms a5-mlp_SC-T$T1-Rc0.1 a5-analytic_lifetime-T$T2-Rc0.1 a5-gbdt_SC-T0-Rc0.1 2>&1 | grep -v -i "warn\|nested" | tail -8
echo SMOKE EXIT $?
