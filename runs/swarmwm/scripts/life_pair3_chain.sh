#!/bin/bash
# after PAIR (greedy, q3u) on the eval scenes: v3 objective predictions (PAIR3) for the same candidates, then analyses
S=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/scripts; L=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/logs
O=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/planning3
until grep -q "^exit" $L/life_pair_q3u.log 2>/dev/null; do sleep 30; done
for A in greedy-objt-L0 q3u-T9.21; do
  bash $S/lifetime.sh PAIR3 eval 12 12 0 2 $A > $L/life_pair3_$A.log 2>&1
  bash $S/life_pair_analyse.sh eval $A $O/pair_$A.json > $L/life_pair_analyse_$A.log 2>&1
done
echo "exit $?" >> $L/life_pair3_q3u-T9.21.log
