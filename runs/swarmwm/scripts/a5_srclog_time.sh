#!/bin/bash
# timing of a5srclog.py with the four label-scaling source arms on 2 row-1 train scenes (offset 1), scratch output
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; PY=/home/uservutl/envs/semcom-a/bin/python
OUTD=$W/a5/srclog_time; mkdir -p $OUTD
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1 A5_MODELS=$W/a5/models_round1
export PLAN_OUT=$OUTD COV2_SCENE_STRIDE=12 COV2_SCENE_OFFSET=1 PLAN_VALID=$R/runs/swarmwm/planning3/validity.json
st=$SECONDS
$PY -I $R/swarmbridge/experiments/swarmwm/w0/a5srclog.py $W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json \
  $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt \
  $OUTD/summary.json --max_scenes 2 --procs 2 --nboot 1 \
  --arms greedy-objt-L0-Rc0.1-Osn7 q3u-T9.21-Rc0.1 rand-P0.3-Rc0.1 a5-mlp_SC-T0.17633-Rc0.1 > $OUTD/run.log 2>&1
echo "SRCLOG4_WALL $((SECONDS - st)) s exit $?" >> $OUTD/run.log
