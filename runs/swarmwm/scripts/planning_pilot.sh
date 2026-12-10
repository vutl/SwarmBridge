#!/bin/bash
set -euo pipefail
R=/mnt/c/Users/USER/Documents/SwarmBridge
W="$HOME/work/swarmwm"
O="$R/runs/swarmwm/planning"
PY="$HOME/envs/semcom-a/bin/python"
mkdir -p "$O"
exec 9>"$W/w0/planning.lock"
flock -n 9
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PLAN_OUT="$O/${1:-smoke}_actions"
export COV2_SCENE_STRIDE=35
arms=(O-OBJT cv-H1 objt-H1 objt-H3)
if [[ "${1:-smoke}" == pilot ]]; then
    arms=(O-OBJT)
    for kind in cv objt future_obs future_both; do
        for horizon in 1 3 5 10; do arms+=("$kind-H$horizon"); done
    done
fi
limit=1
procs=1
if [[ "${1:-smoke}" == pilot ]]; then limit=4; procs=2; fi
"$PY" -I "$R/swarmbridge/experiments/swarmwm/w0/planning.py" "$W/det_train" \
    "$R/runs/swarmwm/data_audit/timebase_trainval.json" "$W/gt/gt_tracks_train.npz" \
    "$HOME/data/uav3d/v1.0" "$W/w0/tracks_train_m0.npz" "$W/w0/run1/objt_s0.pt" \
    "$O/${1:-smoke}.json" --max_scenes "$limit" --procs "$procs" --nboot 20 \
    --dump "$W/w0/planning_${1:-smoke}.pkl.gz" --arms "${arms[@]}"
