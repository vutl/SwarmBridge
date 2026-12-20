#!/bin/bash
# Profile A5 PAIR5 label generation (a5prof.py) on <max_scenes> train scenes of one offset, one source arm.
# usage: a5_prof.sh <offset> <max_scenes> <procs> <src_arm> <impl orig|fast> [out_dir]
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/a5
OFF=$1; M=$2; P=$3; ARM=$4; IMPL=$5; OUTD=${6:-$W/a5/prof}
mkdir -p $OUTD
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 COV2_SCENE_STRIDE=12 COV2_SCENE_OFFSET=$OFF
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json A5_SRC=$O/actions A5_ARM=$ARM A5_OUT=$OUTD A5_RX=c0.1
export A5_IMPL=$IMPL A5_PROF_OUT=$OUTD/prof
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w0/a5prof.py $W/det_train \
  $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 \
  $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt $OUTD/summary_prof_off${OFF}_${IMPL}.json --max_scenes $M --procs $P \
  --nboot 1 --arms O-OBJT
