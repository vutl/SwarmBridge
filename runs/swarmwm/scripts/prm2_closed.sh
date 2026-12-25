#!/bin/bash
# PRM version 2 closed loop (predictive-receiver-model.md s9). Waits for flags/feats2_R0.done (prm2_data.sh), then
#   train2   prm_policy.py train2 (counterfactual targets; rules PRMg, ABPRMg, PRM2, ABPRM2, HYB2); PRMg does not use the
#            corrected targets and must reproduce the version-1 PRMg thresholds (checked), so its closed-loop runs are reused
#   closed   ABPRMg, HYB2, ABPRM2, PRM2 (5 thresholds each, -Vack), design 12 + oof 35 scenes, R0 then Li30 then Lb30
#            (models trained on R0 rows and regime-blind in Li30 / Lb30, as declared for version 1)
#   report   against S, SAB, SLB, SC and the centralised greedy / q3u rows, messages only and with ACK bits
# Gate: MemAvailable >= 4.5 GB and at most 18 - procs busy python workers. usage: prm2_closed.sh [procs=3]
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/prm/v2
PY=/home/uservutl/envs/semcom-a/bin/python; P=${1:-3}; F=$O/flags; ST=$O/closed_status.log; CF=$R/runs/swarmwm/chan/flags
V1=$R/runs/swarmwm/prm/v1_contaminated; WV1=$W/prm/v1_contaminated; WD=$W/prm/v2
mkdir -p $F $O/logs $WD/dumps $WD/models
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1 COV2_SCENE_STRIDE=12
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json RXB_MODELS=$W/rxb/models CHAN_MODELS=$W/chan/models
export PRM_OUT=$W/prm/feats_v2 PRM_MODELS=$WD/models PRM_THR=$O/thresholds.json PRM_CH=R0
cd $R/swarmbridge/experiments/swarmwm/w0
COMMON="$W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt"
RULES="ABPRMg HYB2 ABPRM2 PRM2"
say() { echo "$(date '+%F %T') $*" >> $ST; }
waitres() {
  local n=0
  while true; do
    local mem=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
    local np=$(ps -u uservutl -o pcpu=,comm= | awk '$2 ~ /python/ && $1 > 30' | wc -l)
    if [ "$mem" -ge 4500 ] && [ "$np" -le $((18 - P)) ]; then return 0; fi
    [ $((n % 6)) -eq 0 ] && say "waiting for resources before $1 (MemAvailable ${mem} MB, busy python workers $np)"
    n=$((n + 1)); sleep 300
  done
}
thr_arms() {   # $1 rule, $2 suffix
  $PY -I -c "
import json; t=json.load(open('$O/thresholds.json'))['thresholds']['$1']
print(' '.join('a5-prm_$1-T'+('%.5g'%v).replace('-','n')+'-Rc0.1$2' for v in t if v is not None))"
}
check_dump() {  # $1 dump, $2 expected scenes, rest arms
  $PY -I - "$@" <<'PYEOF'
import gzip, pickle, sys
d = pickle.load(gzip.open(sys.argv[1], "rb"))
arms = sys.argv[3:]
ok = len(arms) > 0 and len(d) == int(sys.argv[2]) and all(a in d[s] for s in d for a in arms)
print("complete" if ok else f"INCOMPLETE scenes {len(d)}/{sys.argv[2]}")
sys.exit(0 if ok else 3)
PYEOF
}
closed() {  # $1 regime, $2 tag, $3 chunk name, rest arms
  local reg=$1 tag=$2 ch=$3; shift 3
  local key=closed_${reg}_${tag}_${ch} offs=0 ns=12
  [ "$tag" = oof ] && offs=3,6,9 && ns=35
  [ -f $F/$key.done ] && return 0
  [ $# -eq 0 ] && { say "$key skipped: no arms"; return 0; }
  waitres $key
  say "$key start ($# arms)"
  COV2_SCENE_OFFSETS=$offs PLAN_OUT=$WD/actions/${reg}_${tag} $PY -I planning3.py $COMMON $O/$key.json --max_scenes 0 \
    --procs $P --nboot 5 --dump $WD/dumps/$key.pkl.gz --arms "$@" > $O/logs/$key.log 2>&1
  local rc=$?
  say "$key exit $rc"
  if [ $rc -eq 0 ] && check_dump $WD/dumps/$key.pkl.gz $ns "$@" >> $O/logs/$key.log 2>&1; then touch $F/$key.done
  else say "$key NOT flagged (exit $rc or incomplete dump); continuing with the next chunk"; fi
}
report() {  # $1 regime, $2 tag
  local reg=$1 tag=$2 J D FAM PAIRS REC AD
  [ -f $F/report_${reg}_${tag}.done ] && return 0
  for rl in $RULES; do [ -f $F/closed_${reg}_${tag}_$rl.done ] || { say "report $reg $tag skipped: $rl incomplete"; return 0; }; done
  local PT=$($PY -I -c "import json; print(json.load(open('$R/runs/swarmwm/rxb/matched_$tag.json'))['p_target'])")
  local PJ=$(ls $O/closed_${reg}_${tag}_*.json | tr '\n' ',' | sed 's/,$//'),$V1/closed_${reg}_${tag}_PRMg.json
  local PD_=$(ls $WD/dumps/closed_${reg}_${tag}_*.pkl.gz | tr '\n' ',' | sed 's/,$//'),$WV1/dumps/closed_${reg}_${tag}_PRMg.pkl.gz
  local V="-CH$reg-Vack" CEN
  if [ "$reg" = R0 ]; then
    if [ "$tag" = design ]; then D=$W/w0/planning3_p3base.pkl.gz,$W/w0/planning3_p3a2.pkl.gz,$W/rxb/closed_design.pkl.gz
    else D=$W/a5/gen_oof.pkl.gz,$W/rxb/closed_oof.pkl.gz; fi
    J=$R/runs/swarmwm/rxb/matched_$tag.json
    FAM="S=a5-rxb_S-Rc0.1,SAB=a5-rxb_SAB-Rc0.1,SLB=a5-rxb_SLB-Rc0.1,SC=a5-rxb_SC-Rc0.1,greedy=greedy-objt-Rc0.1-Osn7,q3u=q3u-Rc0.1"
    AD=$WD/actions/${reg}_${tag},$WV1/actions/${reg}_${tag}; CEN=",ABPRMg:greedy,HYB2:greedy"
  else
    for c in S SAB SLB SC q3uack; do
      [ -f $CF/closed_${reg}_${tag}_$c.done ] || { say "report $reg $tag skipped: chan chunk $c missing"; return 0; }; done
    J=$(ls $R/runs/swarmwm/chan/closed_${reg}_${tag}_{S,SAB,SLB,SC,q3uack}.json | tr '\n' ',' | sed 's/,$//')
    D=$(ls $W/chan/dumps/closed_${reg}_${tag}_{S,Sack,SAB,SLB,SC,q3uack}.pkl.gz | tr '\n' ',' | sed 's/,$//')
    J=$J,$R/runs/swarmwm/chan/closed_${reg}_${tag}_Sack.json
    FAM="S=a5-rxb_S-Rc0.1$V,SAB=a5-rxb_SAB-Rc0.1$V,SLB=a5-rxb_SLB-Rc0.1$V,SC=a5-rxb_SC-Rc0.1$V,q3u=q3u-Rc0.1$V"
    AD=$W/chan/actions/${reg}_${tag},$WD/actions/${reg}_${tag},$WV1/actions/${reg}_${tag}; CEN=""
  fi
  J=$J,$PJ; D=$D,$PD_
  for rl in PRMg $RULES; do FAM="$FAM,$rl=a5-prm_$rl-Rc0.1$V"; done
  PAIRS="HYB2:ABPRMg,ABPRM2:ABPRMg,PRM2:ABPRMg,ABPRMg:SAB,HYB2:SAB,ABPRM2:SAB,ABPRMg:PRMg,PRM2:PRMg,ABPRMg:S,HYB2:S,ABPRM2:S,PRM2:S,SC:HYB2,SC:ABPRMg,ABPRMg:q3u,HYB2:q3u$CEN"
  REC="ABPRMg,HYB2,ABPRM2,PRM2,PRMg,SAB,SLB"
  waitres "report $reg $tag"
  local ok=1
  for c in "" "--charge_ack"; do
    local out=$O/report_${reg}_${tag}$([ -n "$c" ] && echo _ack).json
    $PY -I chan_report.py prm2_${reg}_$tag $out $J $D --p_target $PT --fam "$FAM" --pairs "$PAIRS" --recover "$REC" \
      --actions $AD --nboot 1000 --procs 2 $c > $O/logs/report_${reg}_${tag}$([ -n "$c" ] && echo _ack).log 2>&1
    local rc=$?; say "report $reg $tag $c exit $rc"; [ $rc -eq 0 ] || ok=0
  done
  [ $ok = 1 ] && touch $F/report_${reg}_${tag}.done
}
say "prm2 closed chain start (procs $P)"
until [ -f $F/feats2_R0.done ]; do sleep 300; done
if [ ! -f $F/train2.done ]; then
  waitres train2; say "train2 start"
  PRM_JOBS=$P $PY -I prm_policy.py train2 > $O/logs/train2.log 2>&1; rc=$?
  say "train2 exit $rc"; [ $rc -eq 0 ] || { say "STOP: training failed"; exit $rc; }
  $PY -I - $O/thresholds.json $V1/thresholds.json >> $O/logs/train2.log 2>&1 <<'PYEOF'
import json, sys
a, b = (json.load(open(p))["thresholds"]["PRMg"] for p in sys.argv[1:3])
ok = all(abs(x - y) < 1e-9 for x, y in zip(a, b))
print("PRMg reproduction", "OK" if ok else f"MISMATCH {a} vs {b}")
sys.exit(0 if ok else 4)
PYEOF
  if [ $? -eq 0 ]; then say "PRMg thresholds reproduce version 1: its closed-loop runs are reused"; touch $F/train2.done
  else say "STOP: PRMg not reproduced (see logs/train2.log)"; exit 4; fi
fi
for reg in R0 Li30 Lb30; do
  for tag in design oof; do
    for rl in $RULES; do closed $reg $tag $rl $(thr_arms $rl -CH$reg-Vack); done
    report $reg $tag
  done
  say "prm2 $reg DONE"
done
say "PRM2 CLOSED DONE"
