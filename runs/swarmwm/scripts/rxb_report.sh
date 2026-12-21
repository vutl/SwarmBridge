#!/bin/bash
# Receiver-belief closed-loop report (receiver-belief.md s6): q3uc contrasts, gap recovery CI, FP/tracking split.
# usage: rxb_report.sh design|oof [nboot=1000] [procs=2]
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/rxb; TAG=$1
PY=/home/uservutl/envs/semcom-a/bin/python; NB=${2:-1000}; P=${3:-2}
export OMP_NUM_THREADS=1
if [ "$TAG" = design ]; then D=$W/w0/planning3_p3base.pkl.gz,$W/w0/planning3_p3a2.pkl.gz,$W/rxb/closed_design.pkl.gz
else D=$W/a5/gen_oof.pkl.gz,$W/rxb/closed_oof.pkl.gz; fi
OUT=$O/report_$TAG.json; [ "$NB" != 1000 ] && OUT=$O/report_${TAG}_nb$NB.json
$PY -I $R/swarmbridge/experiments/swarmwm/w0/rxb_closed_report.py $TAG $OUT $O/matched_$TAG.json $D --nboot $NB --procs $P \
  > $O/logs/report_${TAG}_nb$NB.log 2>&1
echo "$(date '+%F %T') report $TAG nboot $NB exit $?" >> $O/status.log
