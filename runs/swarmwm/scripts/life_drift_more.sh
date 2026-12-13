#!/bin/bash
S=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/scripts; L=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/logs
W=/home/uservutl/work/swarmwm/w0
until grep -q "^exit" $L/life_drift_fit6.log 2>/dev/null; do sleep 20; done
for o in 3 9; do bash $S/lifetime.sh DRIFT fit$o 0 12 $o 2 > $L/life_drift_fit$o.log 2>&1; done
mkdir -p $W/lifetime_fit; cp $W/lifetime_fit3/drift_*.npz $W/lifetime_fit6/drift_*.npz $W/lifetime_fit9/drift_*.npz $W/lifetime_fit/
echo "exit $?" >> $L/life_drift_fit9.log
