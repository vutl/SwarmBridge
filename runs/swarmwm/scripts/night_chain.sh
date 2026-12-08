#!/bin/bash
# overnight chain 08-09/12: waits for the exploratory ISWM grid, then
# (1) ISWM v2 grid (corrected oracles), (2) coverage2 seed 0 rerun with 500 bootstrap draws (factorial CIs) + dump,
# (3) coverage2 OBJ-T seed 1 on the factorial arms (seed robustness)
R=/mnt/c/Users/USER/Documents/SwarmBridge; S=$R/runs/swarmwm/scripts; L=$R/runs/swarmwm/logs; O=$R/runs/swarmwm/w0; W=/home/uservutl/work/swarmwm/w0
until grep -q "^exit" $L/iswm.log 2>/dev/null; do sleep 60; done
ISWM_GRID=v2 ISWM_NBOOT=200 bash $S/iswm_run.sh 0 $O/iswm2_val.json --procs 4 --dump $W/iswm2_val.pkl.gz > $L/iswm2.log 2>&1
echo "exit $?" >> $L/iswm2.log
bash $S/cov2_run.sh 0 $O/coverage2_val_b500.json --procs 4 --nboot 500 --dump $W/coverage2_val.pkl.gz > $L/coverage2_b500.log 2>&1
echo "exit $?" >> $L/coverage2_b500.log
A="O-KF O-CV O-OBJT"
for pol in full et1; do for d in d1 d2; do for c in CV OBJT; do for m in CV OBJT; do A="$A S-$c-$m-$pol-$d"; done; done; done; done
MODEL=$W/run1/objt_s1.pt bash $S/cov2_run.sh 0 $O/coverage2_val_s1.json --procs 4 --nboot 300 --arms $A > $L/coverage2_s1.log 2>&1
echo "exit $?" >> $L/coverage2_s1.log
