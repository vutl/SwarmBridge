#!/bin/bash
# waits for the coverage2 full run, then runs the ISWM-lite grid (138 arms, val)
R=/mnt/c/Users/USER/Documents/SwarmBridge; L=$R/runs/swarmwm/logs
until grep -q "^exit" $L/coverage2.log 2>/dev/null; do sleep 60; done
bash $R/runs/swarmwm/scripts/iswm_run.sh 0 $R/runs/swarmwm/w0/iswm_val.json --procs 4 > $L/iswm.log 2>&1
echo "exit $?" >> $L/iswm.log
