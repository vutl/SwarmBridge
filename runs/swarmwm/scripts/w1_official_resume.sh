#!/bin/bash
# 09/12 resume of the G-W2 official TrackingEval cross-check (killed by machine shutdown)
L=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/logs
bash /mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/scripts/w1_official.sh tuned > $L/w1_official_resume.log 2>&1
echo "exit $?" >> $L/w1_official_resume.log
