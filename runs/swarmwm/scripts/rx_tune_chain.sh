#!/bin/bash
S=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/scripts; L=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/logs
until grep -q "^exit" $L/plan2_f6.log 2>/dev/null; do sleep 30; done
bash $S/rx_tune.sh f6 2 > $L/rx_tune_f6.log 2>&1
echo "exit $?" >> $L/rx_tune_f6.log
