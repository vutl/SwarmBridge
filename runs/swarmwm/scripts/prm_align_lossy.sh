#!/bin/bash
# Declared in predictive-receiver-model.md s10.3 ("if the label helps in R0, Li30 and Lb30 follow with the same models"):
# same models and thresholds as R0, regimes Li30 then Lb30. Flags are shared with prm_align.sh, so R0 steps are not repeated.
# usage: prm_align_lossy.sh [procs=3] [max busy workers=17]   (launch hidden)
REGS="Li30 Lb30" exec /bin/bash /mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/scripts/prm_align.sh ${1:-3} ${2:-17}
