#!/bin/bash
set -euo pipefail
R=/mnt/c/Users/USER/Documents/SwarmBridge
S="$R/runs/swarmwm/scripts"
O="$R/runs/swarmwm/planning"
PY="$HOME/envs/semcom-a/bin/python"
mkdir -p "$O"
exec > "$O/chain.log" 2>&1
exec 8>"$HOME/work/swarmwm/w0/planning_chain.lock"
flock -n 8
trap 'status=$?; echo "exit $status $(date -Is)"' EXIT
echo "START $(date -Is)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" -B "$R/swarmbridge/experiments/swarmwm/w0/test_planning.py"
bash "$S/planning_pilot.sh" pilot
"$PY" -B "$R/swarmbridge/experiments/swarmwm/w0/summarize_planning.py" "$O" \
    --dump "$HOME/work/swarmwm/w0/planning_pilot.pkl.gz"
