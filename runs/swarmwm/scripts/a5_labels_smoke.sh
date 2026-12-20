#!/bin/bash
# a5labels.py smoke + unprofiled timing on 3 row-1 train scenes (offset 1: scene_0002/0019/0037), four source arms, the
# December source logs as input. Seeds follow a5fast.stable_seed, so these labels are a timing/plumbing check only
# (output in ~/work/swarmwm/a5/labels_smoke, not used for training).
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; PY=/home/uservutl/envs/semcom-a/bin/python
OUTD=$W/a5/labels_smoke; mkdir -p $OUTD
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 COV2_SCENE_STRIDE=12 COV2_SCENE_OFFSET=1
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json A5_SRC=$R/runs/swarmwm/a5/actions A5_OUT=$OUTD A5_RX=c0.1
export A5_ARMS=greedy-objt-L0-Rc0.1-Osn7,q3u-T9.21-Rc0.1,rand-P0.3-Rc0.1,a5-mlp_SC-T0.17633-Rc0.1
st=$SECONDS
$PY -I $R/swarmbridge/experiments/swarmwm/w0/a5labels.py $W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json \
  $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt \
  $OUTD/summary.json --max_scenes 3 --procs 3 --nboot 1 --arms O-OBJT > $OUTD/run.log 2>&1
echo "SMOKE_WALL $((SECONDS - st)) s exit $?" >> $OUTD/run.log
# resume check: a second start must skip every (scene, arm)
$PY -I $R/swarmbridge/experiments/swarmwm/w0/a5labels.py $W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json \
  $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt \
  $OUTD/summary2.json --max_scenes 3 --procs 3 --nboot 1 --arms O-OBJT > $OUTD/run2.log 2>&1
echo SMOKE_DONE >> $OUTD/run.log
