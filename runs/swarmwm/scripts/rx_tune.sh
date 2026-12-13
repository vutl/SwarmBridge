#!/bin/bash
# receiver-variant tuning by replay on the FIT scenes (offset 6, stride 12) with logged f6 actions. usage: rx_tune.sh <tag> <procs>
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/planning3
TAG=$1; P=$2
mkdir -p $O
export OMP_NUM_THREADS=1 COV2_SCENE_STRIDE=12 COV2_SCENE_OFFSET=6 RX_SRC=$R/runs/swarmwm/planning2/f6_actions
export PLAN_VALID=$O/validity.json
RXS="R0 Rg1 Rg1.5 Rg2 Rg2.5 Rg3 Rg4 Ru0.2 Ru0.3 Ru0.4 Ru0.5 Ru0.6 Rc0 Rc0.1 Rc0.3 Rc1 Rc3 Rg2_c0.1 Rg3_c0.1 Ru0.3_c0.1 Rc0.1_m Ru0.4_m Ru0.4_c0.1_m"
A=""
for s in O-OBJT q3u-T9.21 greedy-objt-L0; do for r in $RXS; do A="$A REPLAY:$s:$r"; done; done
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w0/rx_tune.py $W/det_train \
  $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 \
  $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt $O/rxtune_$TAG.json --max_scenes 12 --procs $P --nboot 200 --arms $A
