#!/bin/bash
S=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/scripts; L=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/logs
bash $S/lifetime.sh PAIR eval 12 12 0 2 greedy-objt-L0 > $L/life_pair_greedy.log 2>&1
bash $S/lifetime.sh PAIR eval 12 12 0 2 q3u-T9.21 > $L/life_pair_q3u.log 2>&1
echo "exit $?" >> $L/life_pair_q3u.log
