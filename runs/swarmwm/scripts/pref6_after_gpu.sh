#!/bin/bash
# Resume pref6 (resumable stages) only after the full-pool GPU detection job has finished: WSL has 12 GB and the
# pref6 mini stage needs ~1.5 GB per process, which starved the detector (21/12). 3 processes leave room for the
# CPU chain, the frozen-A5 new-row run and the receiver-belief work.
L=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/logs/gpu_infer_full.log
until grep -q "FULL_ALL_DONE\|FULL_INCOMPLETE" "$L"; do sleep 300; done
echo "$(date '+%F %T') gpu job finished ($(grep -o 'FULL_[A-Z_]*' "$L" | tail -1)); resuming pref6 with 3 procs" >> /mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/a1/pref6/status.log
exec bash /mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/scripts/pref6_plan.sh 3
