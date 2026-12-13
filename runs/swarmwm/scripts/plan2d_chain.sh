#!/bin/bash
# p2d: future_obs / future_both at extra lambdas so the two families overlap in actual rate (review of 56ee19de)
S=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/scripts; L=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/logs
A="roll-future_obs-H3-L0.00003 roll-future_obs-H3-L0.0001 roll-future_both-H3-L0.00003 roll-future_both-H3-L0.0001"
bash $S/planning2.sh p2d 12 12 2 $A > $L/plan2_p2d.log 2>&1
echo "exit $?" >> $L/plan2_p2d.log
