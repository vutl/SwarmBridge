#!/bin/bash
# learned Q/C phase 1: logging on train scenes (stride 2 -> 70 scenes over all towns), 3 logging policies x 2 delays
R=/mnt/c/Users/USER/Documents/SwarmBridge; S=$R/runs/swarmwm/scripts; L=$R/runs/swarmwm/logs; W=/home/uservutl/work/swarmwm/w0
export COV2_SCENE_STRIDE=2
bash $S/iswm_log.sh 0 $W/qc_log_train.json $W/qc_log_train.npz 2 \
  Q0-d1-N4 Q0-rd-N4 Q1-d1-N4-t2 Q1-rd-N4-t2 Q3-d1-N4 Q3-rd-N4 > $L/qc_log_train.log 2>&1
echo "exit $?" >> $L/qc_log_train.log
