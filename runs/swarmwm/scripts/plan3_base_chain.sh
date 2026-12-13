#!/bin/bash
# planner v3 ablation, objective-independent arms on the 12 evaluation scenes (train split, stride 12, offset 0):
# own-view / q3u / q3uc under the tuned validity-scored receiver Rc0.1 and the best output gate Ru0.2 (A1), greedy A1
S=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/scripts; L=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/logs
until grep -q "^exit" $L/plan2_p2d.log 2>/dev/null; do sleep 60; done
A=""
for RX in Rc0.1 Ru0.2; do
  A="$A O-OBJT-$RX"
  for T in 0 9.21 25 50 100; do A="$A q3u-T$T-$RX"; done
  for T in 9.21 25 50 100; do A="$A q3uc-T$T-$RX"; done
done
for LAM in 0 0.00003 0.0001 0.0003; do A="$A greedy-objt-L$LAM-Ru0.2"; done
bash $S/planning3.sh p3base 12 12 2 $A > $L/plan3_base.log 2>&1
echo "exit $?" >> $L/plan3_base.log
