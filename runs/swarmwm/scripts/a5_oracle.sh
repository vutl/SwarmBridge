#!/bin/bash
# A5 O-closed oracle (prereg 2026-12-15_cisdm/a5-prereg.md s5; DIAGNOSTIC, reads GT): design scenes (offset 0).
# usage: a5_oracle.sh <s_op> <max_scenes> <procs> <out_json> <arms...>   e.g. arms ocl-L0-Rc0.1 ocl-L1-Rc0.1
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/a5
SOP=$1; M=$2; P=$3; OUTJ=$4; shift 4
mkdir -p $O/oracle $O/logs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PLAN_OUT=$O/oracle COV2_SCENE_STRIDE=12 COV2_SCENE_OFFSET=0
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json A5_SOP=$SOP
cd $R/swarmbridge/experiments/swarmwm/w0
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w0/a5oracle.py $W/det_train \
  $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 \
  $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt $OUTJ --max_scenes $M --procs $P --nboot 50 \
  --arms "$@"
