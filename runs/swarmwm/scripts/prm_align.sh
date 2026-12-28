#!/bin/bash
# Objective alignment and geometry ablation, closed loop (declared in predictive-receiver-model.md s10.3-10.4; code prm_align.py,
# prm_aplab.py, prm_geom.py). All rules trained on the 93 December scenes; frozen counterparts: SAB, ABPRMg, HYB2.
#   train ap,bt | geom (prm_geom93.sh, waited for) | train geo | offline (5-fold CV) | closed R0 design, oof | reports
# Closed-loop order: ap and bt first, then geo. Resumable (flags). usage: prm_align.sh [procs=3] [max busy workers=17] ; DRY=1
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; PY=/home/uservutl/envs/semcom-a/bin/python
O=$R/runs/swarmwm/prm/objective; WD=$W/prm/objective; F=$O/flags; ST=$O/status.log; P=${1:-3}; MAXW=${2:-17}; DRY=${DRY:-0}
RV2=$R/runs/swarmwm/prm/v2; WV2=$W/prm/v2; REGS=${REGS:-R0}
mkdir -p $F $O/logs $WD/dumps
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1 COV2_SCENE_STRIDE=12
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json RXB_MODELS=$W/rxb/models CHAN_MODELS=$W/chan/models PRM_CH=R0
unset OBJT_NORM
cd $R/swarmbridge/experiments/swarmwm/w0
COMMON="$W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt"
say() { echo "$(date '+%F %T') $*" >> $ST; [ "$DRY" = 1 ] && echo "# $*"; }
waitres() {   # $1 name, $2 procs
  [ "$DRY" = 1 ] && return 0
  local n=0
  while true; do
    local mem=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo) np=$(ps -u uservutl -o pcpu=,comm= | awk '$2 ~ /python/ && $1 > 30' | wc -l)
    [ "$mem" -ge $((1500 + 800 * $2)) ] && [ "$np" -le $((MAXW - $2)) ] && return 0
    [ $((n % 10)) -eq 0 ] && say "waiting for resources before $1 (MemAvailable ${mem} MB, busy $np)"
    n=$((n + 1)); sleep 120
  done
}
step() {      # $1 flag, $2 procs, rest command
  local k=$1 p=$2; shift 2
  [ -f $F/$k.done ] && return 0
  [ "$DRY" = 1 ] && { echo "[$k] $*"; return 0; }
  waitres $k $p; say "$k start"; "$@" > $O/logs/$k.log 2>&1; local rc=$?; say "$k exit $rc"
  [ $rc -eq 0 ] && touch $F/$k.done || { say "STOP: $k failed (logs/$k.log)"; exit $rc; }
}
fam() { case $1 in ap) echo Ap;; bt) echo Bt;; geo) echo "";; esac; }
thr_arms() {  # $1 set, $2 rule, $3 regime
  $PY -I -c "
import json; t=json.load(open('$O/thr_$1.json'))['thresholds']['$2']
print(' '.join('a5-prm_$2$(fam $1)-T'+('%.5g'%v).replace('-','n')+'-Rc0.1-CH$3-Vack' for v in t))"
}
check_dump() {
  $PY -I - "$@" <<'PYEOF'
import gzip, pickle, sys
d = pickle.load(gzip.open(sys.argv[1], "rb")); arms = sys.argv[3:]
ok = len(arms) > 0 and len(d) == int(sys.argv[2]) and all(a in d[s] for s in d for a in arms)
print("complete" if ok else f"INCOMPLETE scenes {len(d)}/{sys.argv[2]}"); sys.exit(0 if ok else 3)
PYEOF
}
closed() {    # $1 regime, $2 tag, $3 set, $4 rule
  local key=closed_$1_$2_$3_$4 offs=0 ns=12; [ $2 = oof ] && offs=3,6,9 && ns=35
  [ -f $F/$key.done ] && return 0
  local arms=$(thr_arms $3 $4 $1); [ -n "$arms" ] || { say "$key: no arms"; return 1; }
  [ "$DRY" = 1 ] && { echo "[$key] $arms"; return 0; }
  waitres $key $P; say "$key start ($(echo $arms | wc -w) arms)"
  PRM_MODELS=$WD/models_$3 COV2_SCENE_OFFSETS=$offs PLAN_OUT=$WD/actions/$1_$2 \
    $PY -I planning3.py $COMMON $O/$key.json --max_scenes 0 --procs $P --nboot 5 --dump $WD/dumps/$key.pkl.gz --arms $arms > $O/logs/$key.log 2>&1
  local rc=$?; say "$key exit $rc"
  [ $rc -eq 0 ] && check_dump $WD/dumps/$key.pkl.gz $ns $arms >> $O/logs/$key.log 2>&1 && touch $F/$key.done || say "$key NOT flagged"
}
report() {    # $1 regime, $2 tag, $3 name, $4 "set:rule ..."
  local reg=$1 tag=$2 V="-CH$1-Vack" J="" D="" FAM="" key=report_$3_$1_$2
  [ -f $F/$key.done ] && return 0
  for sr in $4; do local s=${sr%%:*} r=${sr##*:}
    [ "$DRY" = 1 ] || [ -f $F/closed_${reg}_${tag}_${s}_$r.done ] || { say "$key skipped: $s $r missing"; return 2; }
    J="$J,$O/closed_${reg}_${tag}_${s}_$r.json"; D="$D,$WD/dumps/closed_${reg}_${tag}_${s}_$r.pkl.gz"; FAM="$FAM,$r$(fam $s)=a5-prm_$r$(fam $s)-Rc0.1$V"; done
  for r in ABPRMg HYB2; do J="$J,$RV2/closed_${reg}_${tag}_$r.json"; D="$D,$WV2/dumps/closed_${reg}_${tag}_$r.pkl.gz"; FAM="$FAM,$r=a5-prm_$r-Rc0.1$V"; done
  if [ $reg = R0 ]; then
    [ $tag = design ] && D="$D,$W/w0/planning3_p3base.pkl.gz,$W/w0/planning3_p3a2.pkl.gz,$W/rxb/closed_design.pkl.gz" || D="$D,$W/a5/gen_oof.pkl.gz,$W/rxb/closed_oof.pkl.gz"
    J="$J,$R/runs/swarmwm/rxb/matched_$tag.json"; FAM="$FAM,S=a5-rxb_S-Rc0.1,SAB=a5-rxb_SAB-Rc0.1,SC=a5-rxb_SC-Rc0.1,greedy=greedy-objt-Rc0.1-Osn7,q3u=q3u-Rc0.1"
  else
    for c in S SAB SC Sack q3uack; do J="$J,$R/runs/swarmwm/chan/closed_${reg}_${tag}_$c.json"; D="$D,$W/chan/dumps/closed_${reg}_${tag}_$c.pkl.gz"; done
    FAM="$FAM,S=a5-rxb_S-Rc0.1$V,SAB=a5-rxb_SAB-Rc0.1$V,SC=a5-rxb_SC-Rc0.1$V,q3u=q3u-Rc0.1$V"
  fi
  local PAIRS="ABPRMgAp:ABPRMg,AB2Ap:SAB,HYB2Ap:HYB2,HYB2Ap:ABPRMgAp,ABPRMgAp:AB2Ap,ABPRMgAp:ABPRMgBt,ABPRMgBt:ABPRMg,ABGs:SAB,ABGcv:ABGs,ABGcv:SAB,ABGo:ABGcv,ABGo:SAB,ABPRMg:ABGo,ABPRMg:ABGcv,ABPRMg:SAB,HYB2:ABPRMg"
  for x in ABPRMgAp AB2Ap HYB2Ap ABPRMgBt ABPRMg ABGcv ABGo; do PAIRS="$PAIRS,$x:q3u,$x:greedy,SC:$x"; done
  local PT=$($PY -I -c "import json; print(json.load(open('$R/runs/swarmwm/rxb/matched_$tag.json'))['p_target'])") ok=1
  [ "$DRY" = 1 ] || waitres $key 2
  for c in "" --charge_ack; do
    local out=$O/$3_${reg}_$tag${c:+_ack}.json
    [ "$DRY" = 1 ] && { echo "[$key $c] $out FAM ${FAM#,}"; continue; }
    $PY -I chan_report.py $3_${reg}_$tag $out ${J#,} ${D#,} --p_target $PT --fam "${FAM#,}" --pairs "$PAIRS" --recover ABPRMgAp,AB2Ap,HYB2Ap,ABPRMg,HYB2,SAB \
      --nboot 1000 --procs 2 $c > $O/logs/$key${c:+_ack}.log 2>&1 || ok=0
  done
  [ "$DRY" = 1 ] && return 0
  say "$key ok=$ok"; [ $ok = 1 ] && touch $F/$key.done
}
say "prm align start (procs $P, regimes $REGS)"
step train_apbt 2 $PY -I prm_align.py train ap,bt --procs 3
for reg in $REGS; do
  for tag in design oof; do
    for sr in ap:ABPRMg ap:AB2 ap:HYB2 bt:ABPRMg; do closed $reg $tag ${sr%%:*} ${sr##*:}; done
    report $reg $tag align "ap:ABPRMg ap:AB2 ap:HYB2 bt:ABPRMg"
  done
done
until [ "$DRY" = 1 ] || [ "$(ls $WD/geom/geom_scene_*.npz 2>/dev/null | wc -l)" -ge 93 ]; do sleep 120; done
step train_geo 2 $PY -I prm_align.py train geo --procs 3
step offline93 3 $PY -I prm_align.py offline --procs 3
for tag in design oof; do
  for r in ABGcv ABGo ABGs; do closed R0 $tag geo $r; done
  report R0 $tag geo "geo:ABGcv geo:ABGo geo:ABGs"
done
say "PRM ALIGN DONE"
