#!/bin/bash
# Channel-regime chain (reports/phases/2026-12-15_cisdm/channel-regimes-design.md). Resumable: every chunk has a flag in
# $O/flags, its own dump and a completeness check (all arms x all scenes in the dump) before the flag is written.
# Before every chunk it waits until WSL MemAvailable >= 4.5 GB and at most 15 - procs busy python workers (CPU > 30%)
# run (re-check every 10 min).
# Order (results arrive regime by regime): for R0, then Li30 Lb30 Li30A Lb30A Li10 Lb10 D4:
#   log   behaviour arms q3u-T9.21 / rand-P0.3 (-V ack) on the 93 A5 train scenes with CHAN_LOG (C-hat training rows)
#   chat  per-regime C-hat (chan_chat.py)
#   closed design (offset 0, 12 scenes) and oof (offsets 3,6,9, 35 scenes), one planning3 run per rule family:
#         R0: SLBr (+ SG unless the rxb SG closed-loop dump exists); other rows of R0 are the existing legacy dumps
#         lossy: S (opt view), S -V ack, SG, SAB, SABp, SLB, SLBr, SC (5 thresholds each, rxb thresholds.json; SABp uses
#         SAB's, SLBr SLB's), q3u-T{0,9.21,25,50,100} and q3uc-T{9.21,25,50,100} in both views
#   report chan_report.py per tag, uncharged and ACK-charged.
# Then greedy-objt-L{0,3e-5,1e-4,3e-4} (opt view) for every lossy regime (planner ~10x the cost of the other arms, so it
# runs after all regimes) and every lossy-regime report again with the greedy rows.
# usage: chan_closed.sh [procs=4]
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/chan
PY=/home/uservutl/envs/semcom-a/bin/python; P=${1:-4}; F=$O/flags; ST=$O/status.log
mkdir -p $F $O/logs $W/chan/log $W/chan/models $W/chan/dumps
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1 COV2_SCENE_STRIDE=12
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json RXB_MODELS=$W/rxb/models CHAN_MODELS=$W/chan/models
cd $R/swarmbridge/experiments/swarmwm/w0
COMMON="$W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt"
say() { echo "$(date '+%F %T') $*" >> $ST; }
waitres() {
  local n=0
  while true; do
    local mem=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
    # busy python workers (lifetime %CPU > 30): idle pool parents / waiting chains do not count (21/12 fix)
    local np=$(ps -u uservutl -o pcpu=,comm= | awk '$2 ~ /python/ && $1 > 30' | wc -l)
    if [ "$mem" -ge 4500 ] && [ "$np" -le $((15 - P)) ]; then return 0; fi
    [ $((n % 6)) -eq 0 ] && say "waiting for resources before $1 (MemAvailable ${mem} MB, busy python workers $np)"
    n=$((n + 1)); sleep 600
  done
}
thr_arms() {   # $1 rule (thresholds of $2), $3 suffix
  $PY -I -c "
import json; t=json.load(open('$R/runs/swarmwm/rxb/thresholds.json'))['thresholds']['$2']
print(' '.join('a5-rxb_$1-T'+('%.5g'%v).replace('-','n')+'-Rc0.1$3' for v in t if v is not None))"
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
  COV2_SCENE_OFFSETS=$offs PLAN_OUT=$W/chan/actions/${reg}_${tag} $PY -I planning3.py $COMMON $O/$key.json --max_scenes 0 \
    --procs $P --nboot 5 --dump $W/chan/dumps/$key.pkl.gz --arms "$@" > $O/logs/$key.log 2>&1
  local rc=$?
  say "$key exit $rc"
  if [ $rc -eq 0 ] && check_dump $W/chan/dumps/$key.pkl.gz $ns "$@" >> $O/logs/$key.log 2>&1; then touch $F/$key.done
  else say "$key NOT flagged (exit $rc or incomplete dump); continuing with the next chunk"; fi
}
logstage() {  # $1 regime
  local reg=$1 key=log_$1
  [ -f $F/$key.done ] && return 0
  waitres $key
  say "$key start"
  CHAN_LOG=$W/chan/log/$reg COV2_SCENE_OFFSETS=1,2,4,5,7,8,10,11 PLAN_OUT=$W/chan/actions/log_$reg $PY -I planning3.py \
    $COMMON $O/$key.json --max_scenes 0 --procs $P --nboot 5 --arms q3u-T9.21-Rc0.1-CH$reg-Vack rand-P0.3-Rc0.1-CH$reg-Vack \
    > $O/logs/$key.log 2>&1
  local rc=$? n=$(ls $W/chan/log/$reg/*-CH$reg-Vack.npz 2>/dev/null | wc -l)
  say "$key exit $rc ($n of 186 npz)"
  [ $rc -eq 0 ] && [ "$n" -ge 186 ] && touch $F/$key.done
}
chatstage() {
  local reg=$1 key=chat_$1
  [ -f $F/$key.done ] && return 0
  [ -f $F/log_$reg.done ] || { say "$key skipped: log_$reg not complete"; return 1; }
  say "$key start"
  A5_THREADS=2 $PY -I chan_chat.py $reg $W/chan/log/$reg $W/chan/models > $O/logs/$key.log 2>&1 && touch $F/$key.done
  say "$key exit $?"
}
report() {  # $1 regime, $2 tag
  local reg=$1 tag=$2 X="-CH$1" A J D FAM PAIRS REC
  J=$(ls $O/closed_${reg}_${tag}_*.json 2>/dev/null | tr '\n' ',' | sed 's/,$//')
  D=$(ls $W/chan/dumps/closed_${reg}_${tag}_*.pkl.gz 2>/dev/null | tr '\n' ',' | sed 's/,$//')
  local PT=$($PY -I -c "import json; print(json.load(open('$R/runs/swarmwm/rxb/matched_$tag.json'))['p_target'])")
  if [ "$reg" = R0 ]; then
    if [ "$tag" = design ]; then L=$W/w0/planning3_p3base.pkl.gz,$W/w0/planning3_p3a2.pkl.gz,$W/rxb/closed_design.pkl.gz
    else L=$W/a5/gen_oof.pkl.gz,$W/rxb/closed_oof.pkl.gz; fi
    J=$R/runs/swarmwm/rxb/matched_$tag.json,$J; D=$L,$D
    SG=a5-rxb_SG-Rc0.1-CHR0-Vack
    if [ -f $W/rxb/closed_sg_$tag.pkl.gz ] && [ -f $R/runs/swarmwm/rxb/closed_sg_$tag.json ]; then
      J=$J,$R/runs/swarmwm/rxb/closed_sg_$tag.json; D=$D,$W/rxb/closed_sg_$tag.pkl.gz; SG=a5-rxb_SG-Rc0.1; fi
    FAM="S=a5-rxb_S-Rc0.1,SG=$SG,SAB=a5-rxb_SAB-Rc0.1,SLB=a5-rxb_SLB-Rc0.1,SLBr=a5-rxb_SLBr-Rc0.1-CHR0-Vack,SC=a5-rxb_SC-Rc0.1,greedy=greedy-objt-Rc0.1-Osn7,q3u=q3u-Rc0.1,q3uc=q3uc-Rc0.1"
  else
    V="$X-Vack"
    FAM="S=a5-rxb_S-Rc0.1$X,Sack=a5-rxb_S-Rc0.1$V,SG=a5-rxb_SG-Rc0.1$V,SAB=a5-rxb_SAB-Rc0.1$V,SABp=a5-rxb_SABp-Rc0.1$V,SLB=a5-rxb_SLB-Rc0.1$V,SLBr=a5-rxb_SLBr-Rc0.1$V,SC=a5-rxb_SC-Rc0.1$V,greedy=greedy-objt-Rc0.1-Osn7$X,q3u=q3u-Rc0.1$X,q3uack=q3u-Rc0.1$V,q3uc=q3uc-Rc0.1$X,q3ucack=q3uc-Rc0.1$V"
  fi
  PAIRS="Sack:S,SG:S,SG:Sack,SAB:S,SAB:Sack,SAB:SG,SABp:S,SABp:SAB,SLB:S,SLBr:S,SLBr:SLB,SLBr:SAB,SC:S,SC:SAB,SC:SABp,SC:SLBr,SC:SG"
  for x in S Sack SG SAB SABp SLBr SC; do for b in greedy q3u q3uc q3uack q3ucack; do PAIRS="$PAIRS,$x:$b"; done; done
  REC="Sack,SG,SAB,SABp,SLB,SLBr"
  local AD=$W/chan/actions/${reg}_${tag}
  for c in "" "--charge_ack"; do
    local out=$O/report_${reg}_${tag}$([ -n "$c" ] && echo _ack).json
    $PY -I chan_report.py ${reg}_$tag $out $J $D --p_target $PT --fam "$FAM" --pairs "$PAIRS" --recover "$REC" \
      --actions $AD --nboot 1000 --procs 2 $c > $O/logs/report_${reg}_${tag}$([ -n "$c" ] && echo _ack).log 2>&1
    say "report $reg $tag $c exit $?"
  done
}
regime_chain() {
  local reg=$1 X="-CH$1" V="-CH$1-Vack"
  logstage $reg
  chatstage $reg || return 0
  until [ -f $W/rxb/models/SG.pkl ] && $PY -I -c "import json,sys; sys.exit(0 if 'SG' in json.load(open('$R/runs/swarmwm/rxb/thresholds.json'))['thresholds'] else 1)"; do
    say "waiting for the rxb SG model and thresholds (rxb_policy.py train SG)"; sleep 1800; done
  for tag in design oof; do
    if [ "$reg" = R0 ]; then
      closed R0 $tag SLBr $(thr_arms SLBr SLB $V)
      [ -f $W/rxb/closed_sg_$tag.pkl.gz ] || closed R0 $tag SG $(thr_arms SG SG $V)
    else
      closed $reg $tag S $(thr_arms S S $X)
      closed $reg $tag Sack $(thr_arms S S $V)
      for rl in SG SAB SLB SC; do closed $reg $tag $rl $(thr_arms $rl $rl $V); done
      closed $reg $tag SABp $(thr_arms SABp SAB $V)
      closed $reg $tag SLBr $(thr_arms SLBr SLB $V)
      closed $reg $tag q3u $(for t in 0 9.21 25 50 100; do echo q3u-T$t-Rc0.1$X; done)
      closed $reg $tag q3uack $(for t in 0 9.21 25 50 100; do echo q3u-T$t-Rc0.1$V; done)
      closed $reg $tag q3uc $(for t in 9.21 25 50 100; do echo q3uc-T$t-Rc0.1$X; done)
      closed $reg $tag q3ucack $(for t in 9.21 25 50 100; do echo q3uc-T$t-Rc0.1$V; done)
    fi
    report $reg $tag
  done
  say "$reg DONE"
}
say "chain start (procs $P)"
for reg in R0 Li30 Lb30 Li30A Lb30A Li10 Lb10 D4; do regime_chain $reg; done
# greedy-objt planner (~10x the cost of the other arms) for every lossy regime last, then all reports again
for reg in Li30 Lb30 Li30A Lb30A Li10 Lb10 D4; do
  for tag in design oof; do
    closed $reg $tag greedy $(for l in 0 0.00003 0.0001 0.0003; do echo greedy-objt-L$l-Rc0.1-Osn7-CH$reg; done)
    report $reg $tag
  done
  say "$reg greedy DONE"
done
say "CHAN DONE"
