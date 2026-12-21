#!/bin/bash
# Geometry-only receiver-belief rule SG = S + F_GEO (21/12 review, receiver-belief.md s6). Same training rows, GBDT,
# rate grid and closed-loop scenes as rxb_closed.sh (12 design scenes offset 0, 35 OOF scenes offsets 3,6,9).
# Steps (resumable, flags in runs/swarmwm/rxb/flags/sg_*): train S,SG into models_sg (S retrained only as a
# reproduction check against thresholds.json), closed loop SG, then (after the running 1000-boot reports) matched
# analysis + rxb_closed_report.py with SG for design and oof. usage: rxb_sg.sh [procs=2]
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/rxb
PY=/home/uservutl/envs/semcom-a/bin/python; P=${1:-2}; F=$O/flags; ST=$O/status.log
mkdir -p $F $O/logs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=2 COV2_SCENE_STRIDE=12
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json RXB_OUT=$W/rxb/feats RXB_MODELS=$W/rxb/models_sg
export RXB_THR=$O/thresholds_sg.json
cd $R/swarmbridge/experiments/swarmwm/w0
say() { echo "$(date '+%F %T') sg: $*" >> $ST; }
memwait() { while [ "$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)" -lt 3 ]; do sleep 120; done; }
COMMON="$W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt"
if [ ! -f $F/sg_train.done ]; then
  memwait; say "train start"
  $PY -I rxb_policy.py train S,SG > $O/logs/sg_train.log 2>&1
  rc=$?; say "train exit $rc"; [ $rc -ne 0 ] && exit $rc
  $PY -I -c "
import json, sys
a = json.load(open('$O/thresholds.json'))['thresholds']; b = json.load(open('$O/thresholds_sg.json'))['thresholds']
ok = a['S'] == b['S'] and a['_mean_bits'] == b['_mean_bits']
print('S thresholds reproduced' if ok else f'S MISMATCH {a[\"S\"]} vs {b[\"S\"]}'); sys.exit(0 if ok else 4)" >> $ST 2>&1
  rc=$?; [ $rc -ne 0 ] && { say "STOP: S not reproduced"; exit $rc; }
  touch $F/sg_train.done
fi
ARMS=$($PY -I -c "
import json; t=json.load(open('$O/thresholds_sg.json'))['thresholds']
print(' '.join('a5-rxb_SG-T'+('%.5g'%v).replace('-','n')+'-Rc0.1' for v in t['SG'] if v is not None))")
echo "$ARMS" > $O/arms_sg.txt
export A5_THREADS=1
run() {   # $1 tag, $2 offsets
  memwait; say "$1 start ($(echo $ARMS | wc -w) arms, $P procs)"
  COV2_SCENE_OFFSETS=$2 PLAN_OUT=$O/actions_sg_$1 $PY -I planning3.py $COMMON $O/closed_sg_$1.json --max_scenes 0 \
    --procs $P --nboot 200 --dump $W/rxb/closed_sg_$1.pkl.gz --arms $ARMS > $O/logs/closed_sg_$1.log 2>&1 \
    && touch $F/sg_$1.done
  say "$1 exit $?"
}
[ -f $F/sg_design.done ] || run design 0
[ -f $F/sg_oof.done ] || run oof 3,6,9
[ -f $F/sg_design.done ] && [ -f $F/sg_oof.done ] || { say "STOP: closed loop incomplete"; exit 5; }
say "waiting for the 1000-boot reports (report oof nboot 1000 exit)"
until grep -q "report oof nboot 1000 exit" $ST; do sleep 120; done
for t in design oof; do
  if [ ! -f $F/sg_matched_$t.done ]; then
    memwait; say "matched $t start"; bash $R/runs/swarmwm/scripts/rxb_matched.sh $t
    grep -q "SG" $O/matched_$t.json && touch $F/sg_matched_$t.done; say "matched $t done"
  fi
  if [ ! -f $F/sg_report_$t.done ]; then
    D=$W/a5/gen_oof.pkl.gz,$W/rxb/closed_oof.pkl.gz
    [ $t = design ] && D=$W/w0/planning3_p3base.pkl.gz,$W/w0/planning3_p3a2.pkl.gz,$W/rxb/closed_design.pkl.gz
    memwait; say "report $t start"
    $PY -I rxb_closed_report.py $t $O/report_$t.json $O/matched_$t.json $D,$W/rxb/closed_sg_$t.pkl.gz --nboot 1000 \
      --procs $P > $O/logs/report_${t}_sg.log 2>&1 && touch $F/sg_report_$t.done
    say "report $t exit $?"
  fi
done
say "SG DONE"
