#!/bin/bash
# G-W2: export official-evaluator GT tracks (val 30 scenes, train tuning subset) for the fast evaluator
R=/mnt/c/Users/USER/Documents/SwarmBridge
W=/home/uservutl/work/swarmwm/w1
mkdir -p $W
cd /home/uservutl/work/uav3d_track
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/usr/bin/time -v /home/uservutl/envs/uav3d/bin/python -u $R/swarmbridge/experiments/swarmwm/w1/official.py export val $R/runs/swarmwm/w1/scenes_val.txt $W/gt_val.pkl 2>&1 | grep -E "exported|nusc|Maximum resident|Elapsed|Error|Trace|line"
/home/uservutl/envs/uav3d/bin/python -u $R/swarmbridge/experiments/swarmwm/w1/official.py export train $R/runs/swarmwm/w1/scenes_train_tune.txt $W/gt_train.pkl
echo "exit $?"
