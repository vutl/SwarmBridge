#!/bin/bash
# re-analysis of the ISWM v2 dump (no simulation): oracle vs best classical, knowledge x reliability, at low matched rates
R=/mnt/c/Users/USER/Documents/SwarmBridge; L=$R/runs/swarmwm/logs; W=/home/uservutl/work/swarmwm/w0
export ISWM_GRID=v2 ISWM_NBOOT=200 ISWM_RATES=1.0,1.5,2.0 ISWM_MATCHED=Q7x:Q3,Q8c:Q3,Q8x:Q3,Q7xg:Q7x,Q7xg:Q0g,Q8xg:Q8x,Q7x:Q2,Q3:Q1,Q3:Q0,Q7xg:Q3
bash $R/runs/swarmwm/scripts/iswm_run.sh 0 $R/runs/swarmwm/w0/iswm2_val_extra.json --procs 1 --nboot 200 --load $W/iswm2_val.pkl.gz > $L/iswm2_extra.log 2>&1
echo "exit $?" >> $L/iswm2_extra.log
