#!/bin/bash
# p2c: after p2b. Denser rate grid on the same 12 train scenes (p2a lambda grid jumps from ~0.02 to ~0.16-0.18 kbit/s,
# so linear interpolation between two points is unreliable). Also logs alignment diagnostics.
S=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/scripts; L=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/logs
until grep -q "^exit" $L/plan2_p2b.log 2>/dev/null; do sleep 120; done
A="greedy-objt-L0.00003 greedy-objt-L0.0001 roll-objt-H3-L0.00003 roll-objt-H3-L0.0001 q3u-T50 q3uc-T50 q3uc-T100"
bash $S/planning2.sh p2c 12 12 5 $A > $L/plan2_p2c.log 2>&1
echo "exit $?" >> $L/plan2_p2c.log
