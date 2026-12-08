#!/bin/bash
R=/mnt/c/Users/USER/Documents/SwarmBridge; L=$R/runs/swarmwm/logs
bash $R/runs/swarmwm/scripts/cov2_run.sh 0 $R/runs/swarmwm/w0/coverage2_val.json --procs 3 > $L/coverage2.log 2>&1
echo "exit $?" >> $L/coverage2.log
