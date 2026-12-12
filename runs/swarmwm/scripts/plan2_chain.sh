#!/bin/bash
# planner v2 design-stage runs on train scenes (12 scenes, stride 12) + exhaustive-agreement diagnostic (3 scenes)
S=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/scripts; L=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/logs
A="O-OBJT q3u-T0 q3u-T9.21 q3u-T25 q3u-T100 q3uc-T9.21 q3uc-T25"
A="$A greedy-objt-L0 greedy-objt-L0.0003 greedy-objt-L0.001"
A="$A roll-objt-H3-L0 roll-objt-H5-L0 roll-objt-H10-L0 roll-objt-H3-L0.0003 roll-objt-H3-L0.001"
A="$A roll-cv-H3-L0 roll-future_obs-H3-L0 roll-future_both-H3-L0 beam-objt-H3-W2-L0 beam-objt-H3-W8-L0"
bash $S/planning2.sh p2a 12 12 5 $A > $L/plan2_p2a.log 2>&1
echo "exit $?" >> $L/plan2_p2a.log
PLAN_SHORT=2 PLAN_COMPARE=1 bash $S/planning2.sh p2ex 3 47 3 O-OBJT ex-objt-H3-L0 roll-objt-H3-L0 > $L/plan2_p2ex.log 2>&1
echo "exit $?" >> $L/plan2_p2ex.log
