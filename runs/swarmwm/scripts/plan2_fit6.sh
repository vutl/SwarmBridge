#!/bin/bash
# logged trajectories on the FIT scenes (offset 6, stride 12; disjoint from the 12 evaluation scenes) for receiver tuning
S=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/scripts; L=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/logs
export COV2_SCENE_OFFSET=6
bash $S/planning2.sh f6 12 12 1 O-OBJT q3u-T9.21 greedy-objt-L0 > $L/plan2_f6.log 2>&1
echo "exit $?" >> $L/plan2_f6.log
