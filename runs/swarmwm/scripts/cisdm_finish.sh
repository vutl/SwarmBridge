#!/bin/bash
# CISDM finisher (unattended, detached): matched-rate analyses + numeric auto-summary; flags for the commit watcher.
R=/mnt/c/Users/USER/Documents/SwarmBridge; O=$R/runs/swarmwm/a5; F=$O/post; S=$R/runs/swarmwm/scripts
PY=/home/uservutl/envs/semcom-a/bin/python; ST=$F/status.log
say() { echo "$(date '+%F %T') finisher: $*" >> $ST; }
summ() { cd $R/swarmbridge/experiments/swarmwm && $PY -I cisdm_autosummary.py >> $O/logs/autosummary.log 2>&1; }
say "start"
while [ ! -f $O/matched_round1.json ] && pgrep -f "matched_round1.json" > /dev/null; do sleep 60; done
if [ ! -f $O/matched_round1.json ]; then
  bash $S/a5_matched.sh round1 > $O/logs/matched_round1.log 2>&1; say "matched round1 exit $?"
fi
summ; touch $F/finisher_round1.flag
until grep -q "A5 POST DONE" $ST; do sleep 120; done
bash $S/a5_matched.sh round2 > $O/logs/matched_round2.log 2>&1; say "matched round2 exit $?"
summ; touch $F/finisher_a5.flag
until grep -q "PREF POST DONE" $R/runs/swarmwm/a1/pref5/post_status.log; do sleep 120; done
summ; touch $F/finisher_all.flag; say "ALL DONE"
