#!/bin/bash
# ETSI-style baseline (predictive-receiver-model.md s10.10): closed loop R0, design then OOF, and the comparison with the simple
# priorities, the planners and the learned rules. Needs etsi/thresholds.json (etsi_calib.sh). usage: etsi_closed.sh [procs=2] [max busy workers=18]
# DRY=1 prints and checks that the inputs exist.   Resumable, launch hidden.
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; PY=/home/uservutl/envs/semcom-a/bin/python
P=${1:-2}; MAXW=${2:-18}; DRY=${DRY:-0}
O=$R/runs/swarmwm/etsi; WD=$W/etsi; F=$O/flags; ST=$O/status.log; OA=$R/runs/swarmwm/prm/objective; WA=$W/prm/objective
mkdir -p $F $O/logs $WD/dumps $WD/actions
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1 OMP_NUM_THREADS=1 COV2_SCENE_STRIDE=12 PLAN_VALID=$R/runs/swarmwm/planning3/validity.json
unset OBJT_NORM
cd $R/swarmbridge/experiments/swarmwm/w0
COMMON="$W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt"
say() { [ "$DRY" = 1 ] && echo "# $*" || echo "$(date '+%F %T') $*" >> $ST; }
waitres() {   # $1 name, $2 procs
  local n=0
  while true; do
    local mem=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo) np=$(ps -u uservutl -o pcpu=,comm= | awk '$2 ~ /python/ && $1 > 30' | wc -l)
    [ "$mem" -ge $((1200 + 800 * $2)) ] && [ "$np" -le $((MAXW - $2)) ] && return 0
    [ $((n % 15)) -eq 0 ] && say "waiting for resources before $1 (MemAvailable ${mem} MB, busy $np)"
    n=$((n + 1)); sleep 120
  done
}
say "start (procs $P)"
[ "$DRY" = 1 ] || until [ -f $O/thresholds.json ]; do sleep 60; done
ARMS=$($PY -I -c "
import json; t=json.load(open('$O/thresholds.json'))['thresholds']['etsi']
print(' '.join(f'a5-etsi-T{v:.6g}-Rc0.1' for v in dict.fromkeys([0.0]+sorted(t))), 'a5-etsiq-T0-Q0.45-Rc0.1 a5-etsiq-T0-Q0.6-Rc0.1 a5-etsiq-T0-Q0.75-Rc0.1')")
for tag in design oof; do
  key=closed_R0_$tag; offs=0; ns=12; [ $tag = oof ] && offs=3,6,9 && ns=35
  if [ ! -f $F/$key.done ]; then
    [ "$DRY" = 1 ] && echo "[$key] $ARMS" || { waitres $key $P; say "$key start ($(echo $ARMS | wc -w) arms)"
    COV2_SCENE_OFFSETS=$offs PLAN_OUT=$WD/actions/R0_$tag $PY -I planning3.py $COMMON $O/$key.json --max_scenes 0 --procs $P --nboot 5 \
      --dump $WD/dumps/$key.pkl.gz --arms $ARMS > $O/logs/$key.log 2>&1; rc=$?; say "$key exit $rc"
    [ $rc -eq 0 ] && $PY -I -c "
import gzip, pickle, sys
d = pickle.load(gzip.open('$WD/dumps/$key.pkl.gz', 'rb')); sys.exit(0 if len(d) == $ns and all(a in d[s] for s in d for a in '''$ARMS'''.split()) else 3)" && touch $F/$key.done || { say "STOP: $key"; exit 3; }; }
  fi
  [ -f $F/report_$tag.done ] && continue
  V=-Rc0.1-CHR0-Vack; J=$O/$key.json; D=$WD/dumps/$key.pkl.gz; FAM="etsi=a5-etsi-Rc0.1,etsiq=a5-etsiq-Rc0.1"
  for x in r_only:exist age_only:age cov_only:cov analytic_lifetime:life; do FAM="$FAM,${x##*:}=a5-${x%%:*}_ts-Rc0.1"; done
  for x in ap:ABPRMg:Ap ap:AB2:Ap bt:ABPRMg:Bt; do IFS=: read s r u <<< "$x"
    J=$J,$OA/closed_R0_${tag}_${s}_$r.json; D=$D,$WA/dumps/closed_R0_${tag}_${s}_$r.pkl.gz; FAM="$FAM,$r$u=a5-prm_$r$u$V"; done
  J=$J,$R/runs/swarmwm/prm/v2/closed_R0_${tag}_ABPRMg.json,$R/runs/swarmwm/rxb/matched_$tag.json; D=$D,$W/prm/v2/dumps/closed_R0_${tag}_ABPRMg.pkl.gz,$W/rxb/closed_$tag.pkl.gz
  [ $tag = design ] && { J=$J,$R/runs/swarmwm/a5/closed_tiesafe.json; D=$D,$W/a5/gen_tiesafe.pkl.gz,$W/w0/planning3_p3base.pkl.gz,$W/w0/planning3_p3a2.pkl.gz; } \
    || { J=$J,$R/runs/swarmwm/a5/gen_oof.json; D=$D,$W/a5/gen_oof.pkl.gz; }
  FAM="$FAM,ABPRMg=a5-prm_ABPRMg$V,S=a5-rxb_S-Rc0.1,SAB=a5-rxb_SAB-Rc0.1,SC=a5-rxb_SC-Rc0.1,greedy=greedy-objt-Rc0.1-Osn7,q3u=q3u-Rc0.1"
  PT=$($PY -I -c "import json; print(json.load(open('$R/runs/swarmwm/rxb/matched_$tag.json'))['p_target'])")
  PR="ABPRMgAp:etsi,ABPRMgAp:etsiq,etsi:etsiq,ABPRMgAp:exist,ABPRMgAp:age,ABPRMgAp:cov,ABPRMgAp:life,ABPRMgBt:etsi,ABPRMg:etsi,AB2Ap:etsi,S:etsi,greedy:etsi,q3u:etsi,etsi:exist,etsi:age,etsi:cov,etsi:life,ABPRMgAp:greedy"
  [ "$DRY" = 1 ] && { ls ${J//,/ } ${D//,/ } 2>&1 | grep -i "no such"; echo "[report_$tag] p_target $PT $FAM"; continue; }
  waitres report_$tag 2; say "report_$tag start"
  $PY -I chan_report.py etsi_R0_$tag $O/etsi_R0_$tag.json $J $D --p_target $PT --fam "$FAM" --pairs "$PR" --nboot 1000 --procs 2 > $O/logs/report_$tag.log 2>&1
  rc=$?; say "report_$tag exit $rc"; [ $rc -eq 0 ] && touch $F/report_$tag.done
done
say "ETSI DONE"
