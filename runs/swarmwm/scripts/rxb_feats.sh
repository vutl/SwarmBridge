#!/bin/bash
# Receiver-belief features (rxbelief.py feats) for the PAIR5 decisions of the 4 source arms on TRAIN scenes.
# usage: rxb_feats.sh <procs> [offsets...]   (default offsets 1 2 4 5 7 8 10 11; max_scenes 0 = all at the offset)
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm
P=${1:-4}; shift; OFFS=${@:-1 2 4 5 7 8 10 11}
OUTD=$W/rxb/feats; mkdir -p $OUTD
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 COV2_SCENE_STRIDE=12
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json A5_SRC=$R/runs/swarmwm/a5/actions A5_OUT=$W/a5/pair5 A5_RX=c0.1
export RXB_OUT=$OUTD
for OFF in $OFFS; do
  export COV2_SCENE_OFFSET=$OFF
  echo "$(date '+%F %T') offset $OFF start" >> $OUTD/status.log
  /home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w0/rxbelief.py feats $W/det_train \
    $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 \
    $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt $OUTD/summary_off${OFF}.json --max_scenes ${RXB_MAX:-0} --procs $P \
    --nboot 1 --arms O-OBJT > $OUTD/log_off${OFF}.txt 2>&1
  echo "$(date '+%F %T') offset $OFF rc=$?" >> $OUTD/status.log
done
echo "$(date '+%F %T') ALL DONE" >> $OUTD/status.log
