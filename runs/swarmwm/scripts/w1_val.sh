#!/bin/bash
# G-W2 step 2: val (30 scenes x 5 UAVs), every arm at its TRAIN-tuned max_miss and at fixed max_miss 2 and 6;
# scene bootstrap (1000) of differences vs W1-0; 3 processes (W1-0 recomputed in each, same bootstrap draws)
R=/mnt/c/Users/USER/Documents/SwarmBridge
W=/home/uservutl/work/swarmwm/w1
O=$R/runs/swarmwm/w1
SEED=${1:-0}
PY="/home/uservutl/envs/semcom-a/bin/python -I -W ignore $R/swarmbridge/experiments/swarmwm/w1/run_w1.py val $W/gt_val.pkl /home/uservutl/work/swarmwm/det_val"
C="--max_miss 2 6 --tuned $O/tune_train.json --seed_model $SEED --nboot 1000"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ "$SEED" = 0 ]; then
  $PY $O/val_p1_s0.json --arms W1-0d W1-0 W1-1 $C --write_json $W/json_val --json_arms W1-0 W1-0d > $W/val_p1_s0.log 2>&1 &
  $PY $O/val_p2_s0.json --arms W1-0 W1-2 W1-3 $C > $W/val_p2_s0.log 2>&1 &
  $PY $O/val_p3_s0.json --arms W1-0 W1-3L W1-4 W1-5 $C > $W/val_p3_s0.log 2>&1 &
else
  shift
  $PY $O/val_s$SEED.json --arms W1-0 "$@" $C > $W/val_s$SEED.log 2>&1 &
fi
wait
cat $W/val_p*_s$SEED.log $W/val_s$SEED.log 2>/dev/null | grep -E "VAL|BOOT|ms/frame|bootstrap|Error|Trace|done"
echo "exit $?"
