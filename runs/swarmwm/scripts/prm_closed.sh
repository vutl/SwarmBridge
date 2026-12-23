#!/bin/bash
# PRM chain (reports/phases/2026-12-15_cisdm/predictive-receiver-model.md s4-s6). Resumable: every stage has a flag in
# $O/flags; closed-loop chunks have their own dump and a completeness check (all arms x all scenes) before the flag.
# Before every stage it waits until WSL MemAvailable >= 4.5 GB and at most 15 - procs busy python workers (CPU > 30%)
# run (re-check every 10 min). Order:
#   0. wait for flags/feats_R0.done (prm_feats.sh)
#   1. analyse  prm_analyse.py (R0): stage-A prediction metrics vs geometry-only / base rate, stage-B matched-rate
#               utility of S, S+GEO, S+AB, S+LB, S+PRMg, S+PRM, S+AB+PRM (+ S+C, S+Z, S+C+Z diagnostics)
#               -> runs/swarmwm/prm/offline_R0.json
#   2. train    prm_policy.py train (final stage A on all 93 scenes, stage B PRM / PRMg / ABPRM, thresholds at RATES)
#   3. closed   R0 design (offset 0, 12 scenes) and oof (offsets 3,6,9, 35 scenes): a5-prm_<rule>-T<thr>-Rc0.1-CHR0-Vack
#               for PRM, PRMg, ABPRM (5 thresholds each); report against the existing R0 rows
#   4. closed   Li30, Lb30 (same arms with -CH<reg>-Vack; models trained on R0 and regime-blind: p_arr input of R0);
#               report against the chan_closed.sh rows of that regime once they exist (waits for their flags)
# usage: prm_closed.sh [procs=3]
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/prm
PY=/home/uservutl/envs/semcom-a/bin/python; P=${1:-3}; F=$O/flags; ST=$O/status.log; CF=$R/runs/swarmwm/chan/flags
mkdir -p $F $O/logs $W/prm/dumps $W/prm/models
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1 COV2_SCENE_STRIDE=12
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json RXB_MODELS=$W/rxb/models CHAN_MODELS=$W/chan/models
export PRM_OUT=$W/prm/feats PRM_MODELS=$W/prm/models PRM_THR=$O/thresholds.json PRM_CH=R0
cd $R/swarmbridge/experiments/swarmwm/w0
COMMON="$W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt"
RULES="PRM PRMg ABPRM"
say() { echo "$(date '+%F %T') $*" >> $ST; }
waitres() {
  local n=0
  while true; do
    local mem=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
    local np=$(ps -u uservutl -o pcpu=,comm= | awk '$2 ~ /python/ && $1 > 30' | wc -l)
    if [ "$mem" -ge 4500 ] && [ "$np" -le $((15 - P)) ]; then return 0; fi
    [ $((n % 6)) -eq 0 ] && say "waiting for resources before $1 (MemAvailable ${mem} MB, busy python workers $np)"
    n=$((n + 1)); sleep 600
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
ok = len(d) == int(sys.argv[2]) and all(a in d[s] for s in d for a in arms)
print("complete" if ok else f"INCOMPLETE scenes {len(d)}/{sys.argv[2]}")
sys.exit(0 if ok else 3)
PYEOF
}
closed() {  # $1 regime, $2 tag, $3 chunk name, rest arms
  local reg=$1 tag=$2 ch=$3; shift 3
  local key=closed_${reg}_${tag}_${ch} offs=0 ns=12
  [ "$tag" = oof ] && offs=3,6,9 && ns=35
  [ -f $F/$key.done ] && return 0
  waitres $key
  say "$key start ($# arms)"
  COV2_SCENE_OFFSETS=$offs PLAN_OUT=$W/prm/actions/${reg}_${tag} $PY -I planning3.py $COMMON $O/$key.json --max_scenes 0 \
    --procs $P --nboot 5 --dump $W/prm/dumps/$key.pkl.gz --arms "$@" > $O/logs/$key.log 2>&1
  local rc=$?
  say "$key exit $rc"
  if [ $rc -eq 0 ] && check_dump $W/prm/dumps/$key.pkl.gz $ns "$@" >> $O/logs/$key.log 2>&1; then touch $F/$key.done
  else say "$key NOT flagged (exit $rc or incomplete dump); continuing with the next chunk"; fi
}
report() {  # $1 regime, $2 tag
  local reg=$1 tag=$2 J D FAM PAIRS REC AD
  local PT=$($PY -I -c "import json; print(json.load(open('$R/runs/swarmwm/rxb/matched_$tag.json'))['p_target'])")
  local PJ=$(ls $O/closed_${reg}_${tag}_*.json 2>/dev/null | tr '\n' ',' | sed 's/,$//')
  local PD_=$(ls $W/prm/dumps/closed_${reg}_${tag}_*.pkl.gz 2>/dev/null | tr '\n' ',' | sed 's/,$//')
  local V="-CH$reg-Vack"
  if [ "$reg" = R0 ]; then
    if [ "$tag" = design ]; then D=$W/w0/planning3_p3base.pkl.gz,$W/w0/planning3_p3a2.pkl.gz,$W/rxb/closed_design.pkl.gz
    else D=$W/a5/gen_oof.pkl.gz,$W/rxb/closed_oof.pkl.gz; fi
    J=$R/runs/swarmwm/rxb/matched_$tag.json
    FAM="S=a5-rxb_S-Rc0.1,SAB=a5-rxb_SAB-Rc0.1,SLB=a5-rxb_SLB-Rc0.1,SC=a5-rxb_SC-Rc0.1,greedy=greedy-objt-Rc0.1-Osn7,q3u=q3u-Rc0.1,q3uc=q3uc-Rc0.1"
    AD=$W/prm/actions/${reg}_${tag}
  else
    local n=0
    for c in S Sack SAB SLB SC q3uack; do
      until [ -f $CF/closed_${reg}_${tag}_$c.done ]; do
        [ $n -ge 96 ] && { say "report $reg $tag SKIPPED: chan_closed chunk closed_${reg}_${tag}_$c not flagged after 96 h"; return 0; }
        [ $((n % 6)) -eq 0 ] && say "report $reg $tag: waiting for chan_closed chunk closed_${reg}_${tag}_$c"
        n=$((n + 1)); sleep 3600; done
    done
    J=$(ls $R/runs/swarmwm/chan/closed_${reg}_${tag}_{S,Sack,SAB,SLB,SC,q3uack}.json | tr '\n' ',' | sed 's/,$//')
    D=$(ls $W/chan/dumps/closed_${reg}_${tag}_{S,Sack,SAB,SLB,SC,q3uack}.pkl.gz | tr '\n' ',' | sed 's/,$//')
    FAM="S=a5-rxb_S-Rc0.1$V,Sopt=a5-rxb_S-Rc0.1-CH$reg,SAB=a5-rxb_SAB-Rc0.1$V,SLB=a5-rxb_SLB-Rc0.1$V,SC=a5-rxb_SC-Rc0.1$V,q3u=q3u-Rc0.1$V"
    AD=$W/chan/actions/${reg}_${tag},$W/prm/actions/${reg}_${tag}
  fi
  J=$J,$PJ; D=$D,$PD_
  FAM="$FAM,PRM=a5-prm_PRM-Rc0.1$V,PRMg=a5-prm_PRMg-Rc0.1$V,ABPRM=a5-prm_ABPRM-Rc0.1$V"
  PAIRS="PRM:S,PRMg:S,ABPRM:S,PRM:PRMg,PRM:SAB,ABPRM:SAB,PRM:SLB,SC:PRM,SC:ABPRM,PRM:q3u,ABPRM:q3u"
  REC="PRM,PRMg,ABPRM,SAB,SLB"
  for c in "" "--charge_ack"; do
    local out=$O/report_${reg}_${tag}$([ -n "$c" ] && echo _ack).json
    $PY -I chan_report.py prm_${reg}_$tag $out $J $D --p_target $PT --fam "$FAM" --pairs "$PAIRS" --recover "$REC" \
      --actions $AD --nboot 1000 --procs 2 $c > $O/logs/report_${reg}_${tag}$([ -n "$c" ] && echo _ack).log 2>&1
    say "report $reg $tag $c exit $?"
  done
}
say "prm chain start (procs $P)"
until [ -f $F/feats_R0.done ]; do say "waiting for flags/feats_R0.done (prm_feats.sh)"; sleep 1800; done
if [ ! -f $F/analyse_R0.done ]; then
  waitres analyse_R0; say "analyse_R0 start"
  OMP_NUM_THREADS=$P $PY -I prm_analyse.py > $O/logs/analyse_R0.log 2>&1; rc=$?
  say "analyse_R0 exit $rc"; [ $rc -eq 0 ] && touch $F/analyse_R0.done
fi
if [ ! -f $F/train_R0.done ]; then
  waitres train_R0; say "train_R0 start"
  OMP_NUM_THREADS=$P $PY -I prm_policy.py train > $O/logs/train_R0.log 2>&1; rc=$?
  say "train_R0 exit $rc"; [ $rc -eq 0 ] && touch $F/train_R0.done || { say "STOP: training failed"; exit $rc; }
fi
for reg in R0 Li30 Lb30; do
  for tag in design oof; do
    for rl in $RULES; do closed $reg $tag $rl $(thr_arms $rl -CH$reg-Vack); done
    report $reg $tag
  done
  say "prm $reg DONE"
done
say "PRM CHAIN DONE"
