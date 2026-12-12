#!/bin/bash
# p2b: after p2a/p2ex finish. Same 12 train scenes (stride 12) as p2a: fixed future_both (realised delays),
# alignment logging (rhat, rgt, gospa_reach), and a determinism check (unchanged arms must reproduce p2a bits/actions).
S=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/scripts; L=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/logs
until grep -q "^exit" $L/plan2_p2ex.log 2>/dev/null; do sleep 120; done
A="O-OBJT q3u-T0 q3u-T9.21 q3u-T25 q3u-T100 q3uc-T9.21 greedy-objt-L0 greedy-objt-L0.0003"
A="$A roll-objt-H3-L0 roll-objt-H3-L0.0003 roll-future_obs-H3-L0 roll-future_both-H3-L0"
bash $S/planning2.sh p2b 12 12 5 $A > $L/plan2_p2b.log 2>&1
echo "exit $?" >> $L/plan2_p2b.log
