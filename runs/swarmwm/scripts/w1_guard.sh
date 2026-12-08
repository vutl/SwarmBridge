#!/bin/bash
# guard for the G-W2 chain (launched from an agent shell): wait until w1_chain.sh is gone; if it did not finish,
# redo what is missing (val runs, trim, official check). Launched detached via WMI.
R=/mnt/c/Users/USER/Documents/SwarmBridge; S=$R/runs/swarmwm/scripts; O=$R/runs/swarmwm/w1; L=$R/runs/swarmwm/logs
while pgrep -f "w1_chain.sh" > /dev/null || pgrep -f "run_w1.py val" > /dev/null; do sleep 60; done
if grep -q "^exit" $L/w1_chain.log 2>/dev/null; then echo "chain finished itself" > $L/w1_guard.log; exit 0; fi
echo "chain did not finish; resuming $(date)" > $L/w1_guard.log
if [ ! -s $O/val_p1_s0.json ] || [ ! -s $O/val_p2_s0.json ] || [ ! -s $O/val_p3_s0.json ]; then
  bash $S/w1_val.sh 0 >> $L/w1_guard.log 2>&1
fi
bash $S/w1_trim.sh >> $L/w1_guard.log 2>&1
bash $S/w1_official.sh tuned >> $L/w1_guard.log 2>&1
echo "exit $?" >> $L/w1_guard.log
