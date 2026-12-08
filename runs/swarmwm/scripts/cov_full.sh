#!/bin/bash
R=/mnt/c/Users/USER/Documents/SwarmBridge; L=$R/runs/swarmwm/logs
bash $R/runs/swarmwm/scripts/cov_run.sh 0 $R/runs/swarmwm/w0/coverage_val.json > $L/coverage.log 2>&1
echo "exit $?" >> $L/coverage.log
