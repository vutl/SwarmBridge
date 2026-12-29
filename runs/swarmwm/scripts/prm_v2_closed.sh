#!/bin/bash
# Declared in predictive-receiver-model.md s10.7 before evaluation.
#   apx   SAp, SCAp (label U_ap, 93 scenes; models from prm_align.py train apx): closed loop R0 design, oof + report with recovery
#   v2    rules trained on the 639 clean scenes with label dU (…V2) and U_ap (…V2Ap): train (prm_deploy.py full; the U_ap cache is
#         the scale_v2 cache with U replaced), closed loop R0 design, oof, reports
# usage: prm_v2_closed.sh apx|v2 [procs=3] [max busy workers=17] ; DRY=1 prints.   Resumable, launch hidden.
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
say() { echo "$(date '+%F %T') $STAGE: $*" >> $ST; [ "$DRY" = 1 ] && echo "# $*"; }
waitres() {   # $1 name, $2 procs, $3 MB per process (default 800)
  [ "$DRY" = 1 ] && return 0
  local n=0
  while true; do
    local mem=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo) np=$(ps -u uservutl -o pcpu=,comm= | awk '$2 ~ /python/ && $1 > 30' | wc -l)
    [ "$mem" -ge $((1500 + ${3:-800} * $2)) ] && [ "$np" -le $((MAXW - $2)) ] && return 0
    [ $((n % 15)) -eq 0 ] && say "waiting for resources before $1 (MemAvailable ${mem} MB, busy $np)"
    n=$((n + 1)); sleep 120
  done
}
suf() { case $1 in apx|ap) echo Ap;; v2) echo V2;; v2ap) echo V2Ap;; bt) echo Bt;; esac; }
thr() { case $1 in apx) echo $OA/thr_apx.json;; *) echo $O/thr_$1.json;; esac; }
mdl() { case $1 in apx) echo $WA/models_apx;; *) echo $WD/models_$1;; esac; }
thr_arms() { $PY -I -c "
import json; t=json.load(open('$(thr $1)'))['thresholds']['$2']
print(' '.join('a5-prm_$2$(suf $1)-T'+('%.5g'%v).replace('-','n')+'-Rc0.1-CH$3-Vack' for v in t))"; }
check_dump() {
  $PY -I - "$@" <<'PYEOF'
import gzip, pickle, sys
d = pickle.load(gzip.open(sys.argv[1], "rb")); arms = sys.argv[3:]
ok = len(arms) > 0 and len(d) == int(sys.argv[2]) and all(a in d[s] for s in d for a in arms)
print("complete" if ok else f"INCOMPLETE scenes {len(d)}/{sys.argv[2]}"); sys.exit(0 if ok else 3)
PYEOF
}
train() {     # $1 v2|v2ap, $2 PRMS_WORK
  [ -f $F/train_$1.done ] && return 0
  [ "$DRY" = 1 ] && { echo "[train $1] PRMS_WORK=$2"; return 0; }
  waitres "train $1" 1 2900; say "train $1 start"
  OMP_NUM_THREADS=3 PRM_JOBS=1 PRMS_WORK=$2 PRMS_LABELS=$W/a5_v2/scale/cache $PY -I prm_deploy.py train full --out $WD/models_$1 --thr $O/thr_$1.json > $O/logs/train_$1.log 2>&1
  local rc=$?; say "train $1 exit $rc"; [ $rc -eq 0 ] && touch $F/train_$1.done || { say "STOP: train $1"; exit 3; }
}
closed() {    # $1 regime, $2 tag, $3 set, $4 rule
  local key=closed_$1_$2_$3_$4 offs=0 ns=12; [ $2 = oof ] && offs=3,6,9 && ns=35
  [ -f $F/$key.done ] && return 0
  [ "$DRY" = 1 ] && [ ! -f $(thr $3) ] && { echo "[$key] thresholds not there yet"; return 0; }
  local arms=$(thr_arms $3 $4 $1); [ -n "$arms" ] || { say "$key: no arms"; return 1; }
  [ "$DRY" = 1 ] && { echo "[$key] $(mdl $3) $arms"; return 0; }
  waitres $key $P; say "$key start ($(echo $arms | wc -w) arms)"
  PRM_MODELS=$(mdl $3) COV2_SCENE_OFFSETS=$offs PLAN_OUT=$WD/actions/$1_$2 \
    $PY -I planning3.py $COMMON $O/$key.json --max_scenes 0 --procs $P --nboot 5 --dump $WD/dumps/$key.pkl.gz --arms $arms > $O/logs/$key.log 2>&1
  local rc=$?; say "$key exit $rc"
  [ $rc -eq 0 ] && check_dump $WD/dumps/$key.pkl.gz $ns $arms >> $O/logs/$key.log 2>&1 && touch $F/$key.done || say "$key NOT flagged"
}
report() {    # $1 name, $2 tag, $3 "set:rule ..." of this chain, $4 pairs, $5 rules for recovery; rules renamed S / SC by $6 (recovery with one label)
  local V="-CHR0-Vack" J="" D="" FAM="" key=report_$1_R0_$2 tag=$2
  [ -f $F/$key.done ] && return 0
  add() { J="$J,$1"; D="$D,$2"; }; fm() { FAM="$FAM,$1=$2"; }
  for sr in $3; do local s=${sr%%:*} r=${sr##*:} n
    [ "$DRY" = 1 ] || [ -f $F/closed_R0_${tag}_${s}_$r.done ] || { say "$key skipped: $s $r missing"; return 2; }
    add $O/closed_R0_${tag}_${s}_$r.json $WD/dumps/closed_R0_${tag}_${s}_$r.pkl.gz
    n=$r$(suf $s); [ "$6" = 1 ] && { [ $n = SAp ] && n=S; [ $n = SCAp ] && n=SC; }
    fm $n a5-prm_$r$(suf $s)-Rc0.1$V
  done
  for sr in ap:ABPRMg ap:AB2 ap:HYB2; do local s=${sr%%:*} r=${sr##*:}
    add $OA/closed_R0_${tag}_${s}_$r.json $WA/dumps/closed_R0_${tag}_${s}_$r.pkl.gz; fm $r$(suf $s) a5-prm_$r$(suf $s)-Rc0.1$V; done
  for r in ABPRMg HYB2; do add $RV2/closed_R0_${tag}_$r.json $WV2/dumps/closed_R0_${tag}_$r.pkl.gz; fm $r a5-prm_$r-Rc0.1$V; done
  [ $tag = design ] && D="$D,$W/w0/planning3_p3base.pkl.gz,$W/w0/planning3_p3a2.pkl.gz,$W/rxb/closed_design.pkl.gz" || D="$D,$W/a5/gen_oof.pkl.gz,$W/rxb/closed_oof.pkl.gz"
  J="$J,$R/runs/swarmwm/rxb/matched_$tag.json"; fm SAB a5-rxb_SAB-Rc0.1; fm greedy greedy-objt-Rc0.1-Osn7; fm q3u q3u-Rc0.1
  [ "$6" = 1 ] || { fm S a5-rxb_S-Rc0.1; fm SC a5-rxb_SC-Rc0.1; }
  local PT=$($PY -I -c "import json; print(json.load(open('$R/runs/swarmwm/rxb/matched_$tag.json'))['p_target'])")
  [ "$DRY" = 1 ] && { echo "[$key] FAM ${FAM#,} PAIRS $4"; return 0; }
  waitres $key 2
  $PY -I chan_report.py $1_R0_$tag $O/$1_R0_$tag.json ${J#,} ${D#,} --p_target $PT --fam "${FAM#,}" --pairs "$4" --recover $5 --nboot 1000 --procs 2 > $O/logs/$key.log 2>&1
  local rc=$?; say "$key exit $rc"; [ $rc -eq 0 ] && touch $F/$key.done
}
say "start (procs $P)"
if [ "$STAGE" = apx ]; then
  for tag in design oof; do
    for r in SC S; do closed R0 $tag apx $r; done
    report apx $tag "apx:S apx:SC" "SCAp:SC,SAp:S,SCAp:ABPRMgAp,SCAp:AB2Ap,ABPRMgAp:SAp,AB2Ap:SAp,SCAp:q3u,SCAp:greedy,SAp:q3u,SAp:greedy,SCAp:SAp,ABPRMgAp:ABPRMg,ABPRMgAp:greedy" ABPRMgAp,AB2Ap,HYB2Ap,ABPRMg,SAB
    report apxrec $tag "apx:S apx:SC" "SC:S,ABPRMgAp:S,AB2Ap:S,SC:ABPRMgAp,SC:AB2Ap,SC:HYB2Ap" ABPRMgAp,AB2Ap,HYB2Ap 1
  done
elif [ "$STAGE" = v2 ]; then
  C=$W/prm/scale_v2/cache; CA=$W/prm/scale_v2ap/cache
  if [ ! -f $CA/meta.json ] && [ "$DRY" != 1 ]; then                 # same rows and inputs, U = U_ap
    mkdir -p $CA; for f in $C/*.npy; do [ $(basename $f) = U.npy ] || ln -sfn $f $CA/$(basename $f); done
    $PY -I -c "
import numpy as np; r=np.load('$C/rows.npy'); u=np.asarray(np.load('$WA/Uap_v2.npy', mmap_mode='r')[r], np.float32); h=np.load('$C/has.npy')
assert np.isfinite(u[h]).all() and len(u)==len(np.load('$C/U.npy', mmap_mode='r')); np.save('$CA/U.npy', u)" && cp $C/meta.json $CA/meta.json || { say "STOP: U_ap cache"; exit 3; }
  fi
  train v2ap $W/prm/scale_v2ap; train v2 $W/prm/scale_v2
  PR="ABPRMgV2Ap:ABPRMgAp,ABPRMgV2:ABPRMg,ABPRMgV2Ap:ABPRMgV2,AB2V2Ap:AB2Ap,AB2V2:SAB,ABPRMgV2Ap:AB2V2Ap,ABPRMgV2:AB2V2,HYB2V2Ap:HYB2Ap,HYB2V2:HYB2,HYB2V2Ap:ABPRMgV2Ap,HYB2V2:ABPRMgV2,SC:ABPRMgV2Ap,ABPRMgV2Ap:greedy,ABPRMgV2Ap:q3u,ABPRMgV2:greedy,ABPRMgV2:q3u,AB2V2Ap:greedy,AB2V2Ap:q3u,ABPRMgAp:greedy"
  for tag in design oof; do
    for x in v2ap:ABPRMg v2:ABPRMg v2ap:AB2 v2:AB2; do closed R0 $tag ${x%%:*} ${x##*:}; done
    report v2main $tag "v2ap:ABPRMg v2:ABPRMg v2ap:AB2 v2:AB2" "$PR" ABPRMgV2Ap,ABPRMgV2,AB2V2Ap,AB2V2,ABPRMgAp
  done
  for tag in design oof; do
    for x in v2ap:HYB2 v2:HYB2; do closed R0 $tag ${x%%:*} ${x##*:}; done
    report v2all $tag "v2ap:ABPRMg v2:ABPRMg v2ap:AB2 v2:AB2 v2ap:HYB2 v2:HYB2" "$PR" ABPRMgV2Ap,ABPRMgV2,HYB2V2Ap,HYB2V2
  done
fi
say "DONE"
