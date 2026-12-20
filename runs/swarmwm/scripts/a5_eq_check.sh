#!/bin/bash
# a5fast equivalence set 2 (label-scaling.md): source arms rand-P0.3 (offset 4) and q3u-T9.21 (offset 7), 2 scenes
# each, original vs fast with A5_FAST_CHECK=1 (shortlist priorities asserted bit-identical at every decision); and
# source-log reproduction with the fast shortlist (a5srclog.py, index seed rule) against the committed December logs
# (greedy arm, offset 1, 2 scenes). Phased to keep RAM low (pref6 runs alongside). Result: ~/work/swarmwm/a5/eq_all.txt
S=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/scripts; D=/home/uservutl/work/swarmwm/a5/prof_eq2
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; PY=/home/uservutl/envs/semcom-a/bin/python
OUT=$W/a5/eq_all.txt; : > $OUT
( export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PLAN_OUT=$W/a5/srclog_check COV2_SCENE_STRIDE=12 \
    COV2_SCENE_OFFSET=1 PLAN_VALID=$R/runs/swarmwm/planning3/validity.json A5_SEED_RULE=index
  st=$SECONDS; $PY -I $R/swarmbridge/experiments/swarmwm/w0/a5srclog.py $W/det_train \
    $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 \
    $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt $W/a5/srclog_check.json --max_scenes 2 --procs 2 --nboot 1 \
    --arms greedy-objt-L0-Rc0.1-Osn7; echo "SRCLOG_WALL $((SECONDS - st)) s" ) > $W/a5/srclog_check.log 2>&1
bash $S/a5_prof.sh 4 2 2 rand-P0.3-Rc0.1 orig $D > $D.orig.log 2>&1 &
bash $S/a5_prof.sh 7 2 2 q3u-T9.21-Rc0.1 orig ${D}b > ${D}b.orig.log 2>&1 &
wait
export A5_FAST_CHECK=1
bash $S/a5_prof.sh 4 2 2 rand-P0.3-Rc0.1 fast $D > $D.fast.log 2>&1 &
bash $S/a5_prof.sh 7 2 2 q3u-T9.21-Rc0.1 fast ${D}b > ${D}b.fast.log 2>&1 &
wait
cd $R/swarmbridge/experiments/swarmwm/w0
for d in $D ${D}b $W/a5/prof; do $PY -I test_a5fast.py $d; done >> $OUT 2>&1
$PY -I - $W/a5/srclog_check $R/runs/swarmwm/a5/actions >> $OUT 2>&1 <<'PYEOF'
import json, sys
from pathlib import Path
new, old = Path(sys.argv[1]), Path(sys.argv[2])
fs = sorted(new.glob("*.json"))
assert fs, "no source logs"
for f in fs:
    a, b = json.load(open(f)), json.load(open(old / f.name))
    ok = a["actions"] == b["actions"] and a["bits"] == b["bits"]
    print(("SRCLOG_IDENTICAL" if ok else "SRCLOG_DIFF"), f.name, len(a["actions"]), "actions", a["bits"], "bits")
PYEOF
grep -h "SRCLOG_WALL\|FINISHED\|Traceback\|Error" $W/a5/srclog_check.log >> $OUT
grep -h "PROF\|Traceback\|Error\|assert" $D.*.log ${D}b.*.log >> $OUT
grep -h "STATS" $D/prof/*.txt ${D}b/prof/*.txt >> $OUT
echo EQ2_DONE >> $OUT
