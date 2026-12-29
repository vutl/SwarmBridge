#!/bin/bash
# Matched geometry ablation with the label U_ap (declared in predictive-receiver-model.md s10.9 before evaluation).
#   offline  5-fold CV on the 93 scenes with fold-local reference and beta (prm_align.py offline)
#   closed   ABGoAp (OBJ-T positions), ABGuAp (forecast std only): train on the 93 scenes, closed loop R0 design, oof, reports with
#            AB2Ap (no block), ABPRMgAp (positions + std) and the dU-trained counterparts
# usage: prm_geoap.sh offline|closed [procs=3] [max busy workers=17] ; DRY=1 prints.   Resumable, launch hidden.
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; PY=/home/uservutl/envs/semcom-a/bin/python
STAGE=$1; P=${2:-3}; MAXW=${3:-17}; DRY=${DRY:-0}
O=$R/runs/swarmwm/prm/v2n; WD=$W/prm/v2n; F=$O/flags; ST=$O/status.log
OA=$R/runs/swarmwm/prm/objective; WA=$W/prm/objective; RV2=$R/runs/swarmwm/prm/v2; WV2=$W/prm/v2
mkdir -p $F $O/logs $WD/dumps $WD/actions
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1 OMP_NUM_THREADS=1 COV2_SCENE_STRIDE=12
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json RXB_MODELS=$W/rxb/models CHAN_MODELS=$W/chan/models PRM_CH=R0
unset OBJT_NORM
cd $R/swarmbridge/experiments/swarmwm/w0
COMMON="$W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt"
say() { echo "$(date '+%F %T') geoap-$STAGE: $*" >> $ST; [ "$DRY" = 1 ] && echo "# $*"; }
waitres() {   # $1 name, $2 procs, $3 MB per process (default 800)
  [ "$DRY" = 1 ] && return 0
  local n=0
  while true; do
    local mem=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo) np=$(ps -u uservutl -o pcpu=,comm= | awk '$2 ~ /python/ && $1 > 30' | wc -l)
    [ "$mem" -ge $((1200 + ${3:-800} * $2)) ] && [ "$np" -le $((MAXW - $2)) ] && return 0
    [ $((n % 15)) -eq 0 ] && say "waiting for resources before $1 (MemAvailable ${mem} MB, busy $np)"
    n=$((n + 1)); sleep 120
  done
}
thr_arms() { $PY -I -c "
import json; t=json.load(open('$OA/thr_geoap.json'))['thresholds']['$1']
print(' '.join('a5-prm_$1Ap-T'+('%.5g'%v).replace('-','n')+'-Rc0.1-CHR0-Vack' for v in t))"; }
check_dump() {
  $PY -I - "$@" <<'PYEOF'
import gzip, pickle, sys
d = pickle.load(gzip.open(sys.argv[1], "rb")); arms = sys.argv[3:]
ok = len(arms) > 0 and len(d) == int(sys.argv[2]) and all(a in d[s] for s in d for a in arms)
print("complete" if ok else f"INCOMPLETE scenes {len(d)}/{sys.argv[2]}"); sys.exit(0 if ok else 3)
PYEOF
}
closed() {    # $1 tag, $2 rule
  local key=closed_R0_$1_geoap_$2 offs=0 ns=12; [ $1 = oof ] && offs=3,6,9 && ns=35
  [ -f $F/$key.done ] && return 0
  local arms=$(thr_arms $2); [ -n "$arms" ] || { say "$key: no arms"; return 1; }
  [ "$DRY" = 1 ] && { echo "[$key] $arms"; return 0; }
  waitres $key $P; say "$key start ($(echo $arms | wc -w) arms)"
  PRM_MODELS=$WA/models_geoap COV2_SCENE_OFFSETS=$offs PLAN_OUT=$WD/actions/R0_$1 \
    $PY -I planning3.py $COMMON $O/$key.json --max_scenes 0 --procs $P --nboot 5 --dump $WD/dumps/$key.pkl.gz --arms $arms > $O/logs/$key.log 2>&1
  local rc=$?; say "$key exit $rc"
  [ $rc -eq 0 ] && check_dump $WD/dumps/$key.pkl.gz $ns $arms >> $O/logs/$key.log 2>&1 && touch $F/$key.done || say "$key NOT flagged"
}
report() {    # $1 tag
  local V="-CHR0-Vack" J="" D="" FAM="" tag=$1 key=report_geoap_R0_$1
  [ -f $F/$key.done ] && return 0
  add() { J="$J,$1"; D="$D,$2"; }; fm() { FAM="$FAM,$1=$2"; }
  for r in ABGo ABGu; do
    [ "$DRY" = 1 ] || [ -f $F/closed_R0_${tag}_geoap_$r.done ] || { say "$key skipped: $r missing"; return 2; }
    add $O/closed_R0_${tag}_geoap_$r.json $WD/dumps/closed_R0_${tag}_geoap_$r.pkl.gz; fm ${r}Ap a5-prm_${r}Ap-Rc0.1$V; done
  for x in ap:ABPRMg:Ap ap:AB2:Ap bt:ABPRMg:Bt geo:ABGo:; do IFS=: read s r u <<< "$x"
    add $OA/closed_R0_${tag}_${s}_$r.json $WA/dumps/closed_R0_${tag}_${s}_$r.pkl.gz; fm $r$u a5-prm_$r$u-Rc0.1$V; done
  add $RV2/closed_R0_${tag}_ABPRMg.json $WV2/dumps/closed_R0_${tag}_ABPRMg.pkl.gz; fm ABPRMg a5-prm_ABPRMg-Rc0.1$V
  [ $tag = design ] && D="$D,$W/w0/planning3_p3base.pkl.gz,$W/w0/planning3_p3a2.pkl.gz,$W/rxb/closed_design.pkl.gz" || D="$D,$W/a5/gen_oof.pkl.gz,$W/rxb/closed_oof.pkl.gz"
  J="$J,$R/runs/swarmwm/rxb/matched_$tag.json"; fm SAB a5-rxb_SAB-Rc0.1; fm S a5-rxb_S-Rc0.1; fm SC a5-rxb_SC-Rc0.1; fm greedy greedy-objt-Rc0.1-Osn7; fm q3u q3u-Rc0.1
  local PT=$($PY -I -c "import json; print(json.load(open('$R/runs/swarmwm/rxb/matched_$tag.json'))['p_target'])")
  local PR="ABPRMgAp:ABGoAp,ABGuAp:AB2Ap,ABPRMgAp:ABGuAp,ABGoAp:AB2Ap,ABPRMgAp:AB2Ap,ABGoAp:ABGo,ABPRMg:ABGo,ABGuAp:ABPRMgBt,ABGuAp:greedy,ABGuAp:q3u,ABGoAp:greedy,ABGoAp:q3u,ABPRMgAp:greedy,ABPRMgAp:q3u"
  [ "$DRY" = 1 ] && { echo "[$key] FAM ${FAM#,} J ${J#,}"; ls ${J//,/ } ${D//,/ } 2>&1 | grep -i "no such"; return 0; }
  waitres $key 2
  $PY -I chan_report.py geoap_R0_$tag $O/geoap_R0_$tag.json ${J#,} ${D#,} --p_target $PT --fam "${FAM#,}" --pairs "$PR" --recover ABGoAp,ABGuAp,ABPRMgAp,AB2Ap --nboot 1000 --procs 2 > $O/logs/$key.log 2>&1
  local rc=$?; say "$key exit $rc"; [ $rc -eq 0 ] && touch $F/$key.done
}
say "start (procs $P)"
if [ "$STAGE" = offline ]; then
  [ -f $F/off93_fold.done ] || { waitres offline93 2 900; say "offline93 start"
    $PY -I prm_align.py offline --procs 2 > $O/logs/off93_fold.log 2>&1; rc=$?; say "offline93 exit $rc"; [ $rc -eq 0 ] && touch $F/off93_fold.done; }
elif [ "$STAGE" = closed ]; then
  if [ ! -f $F/train_geoap.done ] && [ "$DRY" != 1 ]; then
    waitres "train geoap" 1 1000; say "train geoap start"
    OMP_NUM_THREADS=2 $PY -I prm_align.py train geoap --procs 1 > $O/logs/train_geoap.log 2>&1; rc=$?; say "train geoap exit $rc"
    [ $rc -eq 0 ] && touch $F/train_geoap.done || { say "STOP: train geoap"; exit 3; }
  fi
  for tag in design oof; do for r in ABGu ABGo; do closed $tag $r; done; report $tag; done
fi
say "DONE"
