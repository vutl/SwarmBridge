#!/bin/bash
# After ctl_stats.sh: rerun it once (fills rxb_design_charged with the broadcast pose model; every other json exists and
# is skipped), then write the markdown summary to reports/phases/2026-12-15_cisdm/stat-sensitivity-results.md.
R=/mnt/c/Users/USER/Documents/SwarmBridge; O=$R/runs/swarmwm/chan/ctl; PY=/home/uservutl/envs/semcom-a/bin/python
until grep -q "STATS DONE" $O/status.log 2>/dev/null; do sleep 300; done
bash $R/runs/swarmwm/scripts/ctl_stats.sh 2
cd $R/swarmbridge/experiments/swarmwm/w0
$PY -I stat_sens_md.py $R/reports/phases/2026-12-15_cisdm/stat-sensitivity-results.md $O/stats >> $O/status.log 2>&1
echo "$(date '+%F %T') stats markdown exit $?" >> $O/status.log
