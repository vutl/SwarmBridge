#!/bin/bash
# Matched test of channel adaptation (prm_matched.py docstring). The ONLY difference between the compared training sets is the
# channel in which the counterfactual labels were generated: lossy (Li30 / Lb30) against R0, same scenes, same two sources
# (q3u, rand), same label / feature / estimator / threshold code.
#   p1      Part 1, 32 label scenes (data exist): audit, models (R0-trained: regime-free; lossy-trained: per regime; a retrain of
#           the lossy ABPRMg / HYB2 must reproduce prm2_lossy.sh's thresholds, else their closed-loop chunks are not reused),
#           offline matched contrast (stored offline_<reg>.json), closed loop of AB2 / ABPRMg / HYB2, Li30 and Lb30, design 12 +
#           oof 35 scenes, reports with and without ACK bits.
#   labels  Part 2 labels: label reproduction check (one existing 32-scene file regenerated whole, bit-identical), then
#           chan_labels.py on the 93 December scenes (Li30, Lb30 x q3u, rand; closed-loop input files) into $W/chan/labels93.
#   p2      Part 2, 93 scenes: prm_cf targets of the lossy labels, R0 prm2 files with AB of the two sources (checked against the
#           frozen rules' feats_v2), check, audit, models, offline, closed loop, reports.
#   sum     digest of all reports (summary.json).
# Resumable: every stage has a flag in $O/flags; chunks have their own dump and a completeness check. Resource gate before
# every python stage: MemAvailable >= 3 GB + 1 GB per process and >= 4.5 GB, and at most 18 - procs busy python workers
# (CPU > 30%), re-checked every 5 min. The other chains and their scripts are not touched; prm2_lossy.sh outputs are only read.
# usage: prm2_matched.sh [procs=3] [jobs=3] [stages="p1 labels p2 sum"]     (launch hidden: runs/swarmwm/scripts/launch_hidden.ps1)
#        two instances can run side by side with disjoint stages (e.g. "p1" and "labels p2"); p2 waits for labels93.done.
# DRY=1: prints the python stages instead of running them (flags and files go to PM_RES / PM_WD, set them to a temp dir).
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm
O=${PM_RES:-$R/runs/swarmwm/prm/matched}; WD=${PM_WD:-$W/prm/matched}
PY=/home/uservutl/envs/semcom-a/bin/python; P=${1:-3}; J=${2:-3}; STAGES=${3:-"p1 labels p2 sum"}; DRY=${DRY:-0}
F=$O/flags; ST=$O/status.log; CTL=$R/runs/swarmwm/chan/ctl; LF=$R/runs/swarmwm/prm/lossy/flags
REGS="Li30 Lb30"; RULES=${PM_RULES//,/ }; RULES=${RULES:-"AB2 ABPRMg HYB2"}
mkdir -p $F $O/logs $O/runs $WD/dumps $WD/actions $WD/feats93 $WD/feats_r0_93 $WD/ren $W/chan/labels93
unset PRM_PARR_CH PRM_MODELS PRM_THR PRM_SRC PRM_REG PRM_PAIR PRM_ACT PRM_CH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1 COV2_SCENE_STRIDE=12
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json A5_RX=c0.1 RXB_MODELS=$W/rxb/models CHAN_MODELS=$W/chan/models
export PM_RES=$O PM_WD=$WD PM_RULES=${RULES// /,}
cd $R/swarmbridge/experiments/swarmwm/w0
# closed-loop input files of the A5 / closed-loop scenes (det_train) with the full timebase; the 93-scene variants use $O/tb_m93.json
COMMON="$W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt"
COMMON93="$W/det_train $O/tb_m93.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt"
say() { echo "$(date '+%F %T') $*" >> $ST; }
run() { if [ "$DRY" = 1 ]; then say "DRY: $*"; return 0; else "$@"; fi; }
waitres() {   # $1 name, $2 procs (default 1)
  [ "$DRY" = 1 ] && return 0
  local n=0 p=${2:-1}
  while true; do
    local mem=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
    local np=$(ps -u uservutl -o pcpu=,comm= | awk '$2 ~ /python/ && $1 > 30' | wc -l)
    if [ "$mem" -ge $((3000 + 1000 * p)) ] && [ "$mem" -ge 4500 ] && [ "$np" -le $((18 - p)) ]; then return 0; fi
    [ $((n % 6)) -eq 0 ] && say "waiting for resources before $1 (MemAvailable ${mem} MB, busy python workers $np)"
    n=$((n + 1)); sleep 300
  done
}
stage() {   # $1 flag name, $2 procs for the gate, $3 log name, rest = command (env prefixes via env); STOP on failure
  local key=$1 p=$2 lg=$3; shift 3
  [ -f $F/$key.done ] && return 0
  waitres $key $p; say "$key start"
  run "$@" > $O/logs/$lg.log 2>&1
  local rc=$?
  say "$key exit $rc"
  if [ $rc -eq 0 ]; then touch $F/$key.done; else say "STOP: $key failed (see logs/$lg.log)"; exit $rc; fi
}
thr_file() {  # $1 set, $2 t, $3 regime
  [ "$2" = r ] && echo $O/thr_${1}r.json || echo $O/thr_${1}l_$3.json
}
thr_arms() {  # $1 thresholds file, $2 rule, $3 regime -> arm names of the five thresholds
  if [ "$DRY" = 1 ]; then echo "a5-prm_$2-Tdry1-Rc0.1-CH$3-Vack a5-prm_$2-Tdry2-Rc0.1-CH$3-Vack"; return; fi
  $PY -I -c "
import json; t=json.load(open('$1'))['thresholds']['$2']
print(' '.join('a5-prm_$2-T'+('%.5g'%v).replace('-','n')+'-Rc0.1-CH$3-Vack' for v in t if v is not None))"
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
closed() {  # $1 set, $2 t (l lossy-trained / r R0-trained), $3 regime, $4 tag, $5 rule
  local s=$1 t=$2 reg=$3 tag=$4 rl=$5
  local key=m${s}${t}_${reg}_${tag}_${rl} offs=0 ns=12 parr="" models=$WD/models_${s}r
  [ "$tag" = oof ] && offs=3,6,9 && ns=35
  [ "$t" = l ] && parr="PRM_PARR_CH=$reg" && models=$WD/models_${s}l_$reg    # R0-trained: p_arr input of the training channel (R0)
  [ -f $F/$key.done ] && return 0
  local arms=$(thr_arms $(thr_file $s $t $reg) $rl $reg)
  [ -z "$arms" ] && { say "$key skipped: no arms"; return 0; }
  waitres $key $P
  say "$key start ($(echo $arms | wc -w) arms)"
  if [ "$DRY" = 1 ]; then say "DRY: planning3 $key models=$models $parr"; touch $F/$key.done; return 0; fi
  env $parr PRM_MODELS=$models COV2_SCENE_OFFSETS=$offs PLAN_OUT=$WD/actions/${s}${t}_${reg}_${tag} \
    $PY -I planning3.py $COMMON $O/$key.json --max_scenes 0 --procs $P --nboot 5 --dump $WD/dumps/$key.pkl.gz --arms $arms \
    > $O/logs/$key.log 2>&1
  local rc=$?
  say "$key exit $rc"
  if [ $rc -eq 0 ] && check_dump $WD/dumps/$key.pkl.gz $ns $arms >> $O/logs/$key.log 2>&1; then touch $F/$key.done
  else say "$key NOT flagged (exit $rc or incomplete dump); continuing with the next chunk"; fi
}
l32_lossy() {  # $1 regime, $2 tag, $3 rule: lossy-trained 32-scene ABPRMg / HYB2 = prm2_lossy.sh chunk (identical models) or own run
  local reg=$1 tag=$2 rl=$3 n=0
  if [ -f $F/repro_$reg.done ]; then
    while [ ! -f $LF/closed_${reg}_${tag}_$rl.done ] && pgrep -f prm2_lossy.sh > /dev/null && [ "$DRY" != 1 ]; do
      [ $((n % 6)) -eq 0 ] && say "waiting for prm2_lossy.sh chunk closed_${reg}_${tag}_$rl"
      n=$((n + 1)); sleep 600
    done
    [ -f $LF/closed_${reg}_${tag}_$rl.done ] && { say "l32 $reg $tag $rl: reusing prm2_lossy.sh chunk"; return 0; }
  fi
  closed 32 l $reg $tag $rl
}
report() {  # $1 set, $2 regime, $3 tag
  local s=$1 reg=$2 tag=$3 key=report_${1}_${2}_${3}
  [ -f $F/$key.done ] && return 0
  waitres "$key" 2
  local ok=1
  for a in "" "--ack"; do
    local lg=$key$([ -n "$a" ] && echo _ack)
    run $PY -I prm_matched.py report $s $reg $tag $a > $O/logs/$lg.log 2>&1
    local rc=$?; say "$lg exit $rc"; [ $rc -eq 0 ] || ok=0
  done
  [ $ok = 1 ] && touch $F/$key.done || say "$key not flagged (missing chunks or error: logs/$key.log)"
}
models_and_checks() {  # $1 set: audit, models (R0 once, lossy per regime)
  local s=$1
  for reg in $REGS; do
    stage audit_${s}_$reg 1 audit_${s}_$reg $PY -I prm_matched.py audit $s $reg
  done
  stage train_${s}r $J train_${s}r env PRM_JOBS=$J $PY -I prm_matched.py train $s r
  for reg in $REGS; do
    stage train_${s}l_$reg $J train_${s}l_$reg env PRM_JOBS=$J $PY -I prm_matched.py train $s l $reg
  done
}

r0pre() {   # cheap R0 side of the 93-scene set and its check against feats_v2; run before the 22 h of labels so that a mismatch stops early
  if [ ! -f $F/r0feats93.done ]; then     # R0 inputs / targets / belief of the two sources q3u, rand (prm_cf pair5_full mode, A5 pair5 dir)
    waitres r0feats93 $P; say "r0feats93 start"
    run env COV2_SCENE_STRIDE=1 PRM_SRC=pair5_full PRM_PAIR=$W/a5/pair5 PRM_ACT=$R/runs/swarmwm/a5/actions PRM_OUT=$WD/feats_r0_93 PRM_CH=R0 \
      $PY -I prm_matched.py r0feats $COMMON93 $WD/feats_r0_93/summary.json --max_scenes 0 --procs $P --nboot 1 --arms O-OBJT \
      > $O/logs/r0feats93.log 2>&1
    rc=$?; N=$(ls $WD/feats_r0_93/prm2_scene_[0-9][0-9][0-9][0-9].npz 2>/dev/null | wc -l); say "r0feats93 exit $rc ($N of 93 files)"
    if [ "$DRY" = 1 ] || { [ $rc -eq 0 ] && [ "$N" -ge 93 ]; }; then touch $F/r0feats93.done; else say "STOP r0feats93"; exit 3; fi
  fi
  stage verify93 1 verify93 $PY -I prm_matched.py verify93
}

say "prm2 matched chain start (procs $P, jobs $J, stages '$STAGES', rules '$RULES', DRY $DRY)"
stage prep 1 prep $PY -I prm_matched.py prep

# ------------------------------------------------------------------------------------------------ Part 1 (32 label scenes)
if [[ " $STAGES " == *" p1 "* ]]; then
  until [ "$DRY" = 1 ] || $PY -I prm_matched.py rules_ok >> $O/logs/rules_ok.log 2>&1; do
    say "prm_policy does not serve every rule of '$RULES' yet; re-checking in 10 min"; sleep 600
  done
  models_and_checks 32
  for reg in $REGS; do
    if [ ! -f $F/repro_$reg.done ]; then
      if run $PY -I prm_matched.py repro $reg > $O/logs/repro_$reg.log 2>&1; then touch $F/repro_$reg.done; say "repro $reg OK"
      else say "repro $reg MISMATCH: lossy ABPRMg / HYB2 chunks of prm2_lossy.sh are not reused (own chunks run)"; fi
    fi
    stage offline_32_$reg $J offline_32_$reg env PRM_JOBS=$J $PY -I prm_matched.py offline 32 $reg
  done
  for tag in design oof; do
    for reg in $REGS; do
      for rl in $RULES; do closed 32 r $reg $tag $rl; done
      closed 32 l $reg $tag AB2
      for rl in ABPRMg HYB2; do l32_lossy $reg $tag $rl; done
      report 32 $reg $tag
    done
  done
  say "PART 1 DONE"
fi

# ------------------------------------------------------------------------------------------------ Part 2 labels (93 scenes)
if [[ " $STAGES " == *" labels "* ]]; then
  r0pre
  if [ ! -f $F/labelcheck.done ]; then
    # one existing 32-scene file regenerated whole with the code path of the 93-scene run (about 10 min, 1 process)
    waitres labelcheck 2; say "labelcheck start (Li30 q3u scene_0056, whole file)"
    run env PM_TB32=$CTL/tb_chl.json PM_CAP=$WD/cap_scene_0056.pkl $PY -I prm_matched.py labelcheck Li30 q3u scene_0056 \
      > $O/logs/labelcheck.log 2>&1
    rc=$?; say "labelcheck exit $rc"
    [ $rc -eq 0 ] && touch $F/labelcheck.done || { say "STOP: label reproduction failed (logs/labelcheck.log); labels not generated"; exit 6; }
  fi
  if [ ! -f $F/labels93.done ]; then
    waitres labels93 $P; say "labels93 start (Li30, Lb30 x q3u, rand; 93 scenes -> $W/chan/labels93)"
    run env COV2_SCENE_STRIDE=1 CHL_REGS=Li30,Lb30 CHL_SRC=q3u,rand CHL_OUT=$W/chan/labels93 \
      $PY -I chan_labels.py $COMMON93 $O/runs/chl_labels93.json --max_scenes 0 --procs $P --nboot 1 --arms O-OBJT \
      > $O/logs/chl_labels93.log 2>&1
    rc=$?; n=$(ls $W/chan/labels93/chl_Li30_*.pkl.gz $W/chan/labels93/chl_Lb30_*.pkl.gz 2>/dev/null | wc -l)
    say "labels93 exit $rc ($n of 372 files)"
    if [ "$DRY" = 1 ] || { [ $rc -eq 0 ] && [ "$n" -ge 372 ]; }; then touch $F/labels93.done; else say "STOP: labels93 incomplete (re-launch resumes)"; exit 3; fi
  fi
  say "LABELS DONE"
fi

# ------------------------------------------------------------------------------------------------ Part 2 (93 scenes)
if [[ " $STAGES " == *" p2 "* ]]; then
  until [ -f $F/labels93.done ]; do sleep 300; done
  until [ "$DRY" = 1 ] || $PY -I prm_matched.py rules_ok >> $O/logs/rules_ok.log 2>&1; do sleep 600; done
  for reg in $REGS; do      # prm2 targets of the lossy labels (resumable per scene); 93 files expected
    if [ ! -f $F/feats93_$reg.done ]; then
      waitres "feats93 $reg" $P; say "feats93 $reg start"
      run env COV2_SCENE_STRIDE=1 PRM_SRC=chl PRM_REG=$reg CHL_OUT=$W/chan/labels93 PRM_OUT=$WD/feats93 \
        $PY -I prm_cf.py $COMMON93 $WD/feats93/summary_$reg.json --max_scenes 0 --procs $P --nboot 1 --arms O-OBJT \
        > $O/logs/feats93_$reg.log 2>&1
      rc=$?; N=$(ls $WD/feats93/prm2_scene_*_$reg.npz 2>/dev/null | wc -l); say "feats93 $reg exit $rc ($N of 93 files)"
      if [ "$DRY" = 1 ] || { [ $rc -eq 0 ] && [ "$N" -ge 93 ]; }; then touch $F/feats93_$reg.done; else say "STOP feats93 $reg"; exit 3; fi
    fi
  done
  r0pre
  stage check93 1 check93 env PRML_SCENES=$O/scenes93.json PRML_RES=$O/check93 CHL_OUT=$W/chan/labels93 PRM_OUT=$WD/feats93 \
    $PY -I prm_lossy.py check $REGS
  models_and_checks 93
  for reg in $REGS; do
    stage offline_93_$reg $J offline_93_$reg env PRM_JOBS=$J $PY -I prm_matched.py offline 93 $reg
  done
  for tag in design oof; do
    for reg in $REGS; do
      for t in r l; do for rl in $RULES; do closed 93 $t $reg $tag $rl; done; done
      report 93 $reg $tag
    done
  done
  say "PART 2 DONE"
fi
if [[ " $STAGES " == *" sum "* ]]; then
  run $PY -I prm_matched.py summary > $O/logs/summary.log 2>&1; say "summary exit $?"
fi
say "PRM2 MATCHED DONE (stages '$STAGES')"
