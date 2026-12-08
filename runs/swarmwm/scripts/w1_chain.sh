#!/bin/bash
# G-W2 chain: val runs (3 procs) -> trimmed val DB -> official-evaluator validation
R=/mnt/c/Users/USER/Documents/SwarmBridge
S=$R/runs/swarmwm/scripts
bash $S/w1_val.sh 0
bash $S/w1_trim.sh
bash $S/w1_official.sh tuned
echo "exit $?"
