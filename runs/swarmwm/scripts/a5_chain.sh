#!/bin/bash
# A5 data chain (prereg 2026-12-15_cisdm/a5-prereg.md, order of work steps 2-3): behaviour logging BG / BQ / BR on the
# 93 A5 train scenes (offsets 1 2 4 5 7 8 10 11, stride 12), then PAIR5 on every logged trajectory.
S=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/scripts; L=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/a5/logs
mkdir -p $L
ARMS="greedy-objt-L0-Rc0.1-Osn7 q3u-T9.21-Rc0.1 rand-P0.3-Rc0.1"
for OFF in 1 2 4 5 7 8 10 11; do
  bash $S/a5_log.sh $OFF 0 10 $ARMS > $L/log_off$OFF.log 2>&1
done
for OFF in 1 2 4 5 7 8 10 11; do
  for A in $ARMS; do
    bash $S/a5_pair5.sh $OFF 0 10 $A > $L/pair5_off${OFF}_$A.log 2>&1
  done
done
echo "chain done" > $L/chain_done.txt
