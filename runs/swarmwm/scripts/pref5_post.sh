#!/bin/bash
# PRef post-factorial pipeline (prereg 2026-12-15_cisdm/pref-transition-prereg.md s5-s6). Unattended, resumable.
#  1 wait for the main factorial (2420 block lines), analysis -> pref5/plan_analysis_main.json
#  2 best causal arm = max over {M1o,M2o,M1c,M2c,C0c} of the mean (arm - C0) over complete points (rule fixed here)
#  3 mcvar stage (C0 + best arm, stream 32 and M 512 at the 12 subset points) -> plan_mcvar.jsonl + analysis json
# Progress: runs/swarmwm/a1/pref5/post_status.log. usage: pref5_post.sh [procs]
R=/mnt/c/Users/USER/Documents/SwarmBridge; D=$R/runs/swarmwm/a1/pref5; PY=/home/uservutl/envs/semcom-a/bin/python
P=${1:-14}; ST=$D/post_status.log
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $R/swarmbridge/experiments/swarmwm/a1
say() { echo "$(date '+%F %T') $*" >> $ST; }
say "waiting for main factorial"
until [ "$(wc -l < $D/plan_main.jsonl)" -ge 2420 ] && ! pgrep -f "pref5_plan.py --stage main" > /dev/null; do sleep 120; done
say "main done"
$PY -I pref5_plan_analyse.py main > $D/logs/plan_analysis_main.log 2>&1
say "analysis main exit $?"
BEST=$($PY -I -c "
import json, numpy as np
d=json.load(open('$D/plan_analysis_main.json'))['points']
m={a: np.mean([o['contrasts'][a+'-C0'][0] for o in d.values() if a+'-C0' in o['contrasts']]) for a in ('M1o','M2o','M1c','M2c','C0c')}
print(max(m, key=m.get))")
say "best causal arm $BEST"
$PY -I pref5_plan.py --stage mcvar --procs $P --arm $BEST --resume >> $D/logs/plan_mcvar.log 2>&1
say "mcvar exit $?"
$PY -I -c "
import sys, json, numpy as np; sys.path.insert(0,'.')
import pref5_plan_analyse as A
rows=A.load('mcvar'); main=A.load('main'); out={}
for (pt,arm,s,M),bl in rows.items():
    if len(bl)<5: continue
    base=main.get((pt,arm,31,256),{})
    if len(base)<5: continue
    d=np.array([bl[b]['J']-base[b]['J'] for b in range(5)])
    out[f'{pt}|{arm}|s{s}|M{M}']=dict(J=float(np.mean([bl[b]['J'] for b in range(5)])), dJ_vs_main=A.ci(d))
json.dump(dict(design='pref-transition-prereg.md s5 MC variance', best_arm='$BEST', rows=out), open('$D/plan_mcvar_summary.json','w'), indent=1)
print(len(out))" >> $D/logs/plan_mcvar.log 2>&1
say "PREF POST DONE"
