#!/bin/bash
# 23/12 controls and channel-aware utility (channel-regimes-design.md s8; workplan amendment 23/12 items 1, 2, 4).
# Resumable: every chunk has a flag in $O/flags, its own dump and a completeness check (all arms x all scenes) before
# the flag is written. Before every chunk: WSL MemAvailable >= 4.5 GB and at most 15 - procs busy python workers
# (CPU > 30%), re-checked every 10 min. Existing chains (chan_closed.sh, pref6, A5 scaling) are not touched.
# Order (s8.5):
#   1 scg     rxb_policy train S,SCG into $W/rxb/models_scg (S retrained only as a reproduction check); SCG.pkl copied
#             into $W/rxb/models (new file); thresholds in runs/swarmwm/chan/ctl/thresholds_scg.json
#   2 sl      SCG (-Vack) and q3u-T{0,9.21,25,50,100} / q3uc-T{9.21,25,50,100} x {SL0,SLG,SLG110} in R0, Li30, Lb30
#   3 labels  chan_labels.py on the 32 label scenes (Li30, Lb30; sources q3u, rand), chan_train.py, then
#             Sx / SABx / S0x (-Vack) closed loop in Li30, Lb30
#   4 pose    SG / SAB / SLB (-Vack) x {POs2,POh4,POv2,POw4} in R0, then Lb30
#   5 greedy  greedy-objt-L{0,3e-5,1e-4,3e-4} x {SL0,SLG} in R0, Lb30
#   6 labels for Lb30A (if everything else is done) -- queued last, closed loop for it not scheduled
# 26/12: label stages run with COV2_SCENE_STRIDE=1 (the exported stride 12 would have kept 3 of the 32 scenes; found
#        before stage 3 started, the idle chain was restarted with stages 3-6).
# Design = offset 0 (12 scenes), oof = offsets 3,6,9 (35 scenes), the chan chain's scenes.
# usage: ctl_closed.sh [procs=3] [stages="1 2 3 4 5 6"]
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/chan/ctl
PY=/home/uservutl/envs/semcom-a/bin/python; P=${1:-3}; STAGES=${2:-"1 2 3 4 5 6"}; F=$O/flags; ST=$O/closed_status.log
[ "$P" -gt 3 ] && P=3
mkdir -p $F $O/logs $O/runs $W/chan/ctl/dumps $W/chan/ctl/actions $W/chan/labels $W/chan/models
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1 COV2_SCENE_STRIDE=12
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json RXB_MODELS=$W/rxb/models CHAN_MODELS=$W/chan/models
cd $R/swarmbridge/experiments/swarmwm/w0
COMMON="$W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt"
say() { echo "$(date '+%F %T') $*" >> $ST; }
waitres() {   # $1 name, $2 minimum MemAvailable in MB (default 4500)
  local n=0
  while true; do
    local mem=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
    local np=$(ps -u uservutl -o pcpu=,comm= | awk '$2 ~ /python/ && $1 > 30' | wc -l)
    if [ "$mem" -ge ${2:-4500} ] && [ "$np" -le $((15 - P)) ]; then return 0; fi
    [ $((n % 6)) -eq 0 ] && say "waiting for resources before $1 (MemAvailable ${mem} MB, busy python workers $np)"
    n=$((n + 1)); sleep 600
  done
}
thr_arms() {   # $1 rule in the arm, $2 thresholds file, $3 json path (python expr on the loaded json), $4 suffix
  $PY -I -c "
import json; d=json.load(open('$2')); t=$3
print(' '.join('a5-rxb_$1-T'+('%.5g'%v).replace('-','n')+'-Rc0.1$4' for v in t if v is not None))"
}
RXT=$R/runs/swarmwm/rxb/thresholds.json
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
  local key=ctl_${reg}_${tag}_${ch} offs=0 ns=12
  [ "$tag" = oof ] && offs=3,6,9 && ns=35
  [ -f $F/$key.done ] && return 0
  [ $# -eq 0 ] && { say "$key skipped: no arms"; return 0; }
  waitres $key
  say "$key start ($# arms)"
  COV2_SCENE_OFFSETS=$offs PLAN_OUT=$W/chan/ctl/actions/${reg}_${tag} $PY -I planning3.py $COMMON $O/runs/$key.json \
    --max_scenes 0 --procs $P --nboot 5 --dump $W/chan/ctl/dumps/$key.pkl.gz --arms "$@" > $O/logs/$key.log 2>&1
  local rc=$?
  say "$key exit $rc"
  if [ $rc -eq 0 ] && check_dump $W/chan/ctl/dumps/$key.pkl.gz $ns "$@" >> $O/logs/$key.log 2>&1; then touch $F/$key.done
  else say "$key NOT flagged (exit $rc or incomplete dump); continuing with the next chunk"; fi
}
both() { for tag in design oof; do closed "$1" $tag "${@:2}"; done; }   # $1 regime, $2 chunk, rest arms

stage1() {
  [ -f $F/scg_train.done ] && return 0
  waitres scg_train; say "scg_train start"
  RXB_MODELS=$W/rxb/models_scg RXB_THR=$O/thresholds_scg.json $PY -I rxb_policy.py train S,SCG > $O/logs/scg_train.log 2>&1
  local rc=$?
  say "scg_train exit $rc"
  [ $rc -eq 0 ] || return 1
  if $PY -I - $O/thresholds_scg.json $RXT >> $O/logs/scg_train.log 2>&1 <<'PYEOF'
import json, sys
a = json.load(open(sys.argv[1]))["thresholds"]["S"]; b = json.load(open(sys.argv[2]))["thresholds"]["S"]
ok = all(abs(x - y) < 1e-9 for x, y in zip(a, b))
print("S reproduction", "OK" if ok else f"MISMATCH {a} vs {b}")
sys.exit(0 if ok else 4)
PYEOF
  then
    [ -f $W/rxb/models/SCG.pkl ] || cp $W/rxb/models_scg/SCG.pkl $W/rxb/models/SCG.pkl
    touch $F/scg_train.done; say "scg_train flagged (S reproduced)"
  else say "scg_train: S NOT reproduced -> SCG arms not run"; return 1; fi
}
stage2() {
  for reg in R0 Li30 Lb30; do
    X=-CH$reg
    [ -f $F/scg_train.done ] && both $reg SCG $(thr_arms SCG $O/thresholds_scg.json "d['thresholds']['SCG']" $X-Vack)
    for v in SL0 SLG SLG110; do
      both $reg q3u$v $(for t in 0 9.21 25 50 100; do echo q3u-T$t-Rc0.1$X-$v; done)
      both $reg q3uc$v $(for t in 9.21 25 50 100; do echo q3uc-T$t-Rc0.1$X-$v; done)
    done
    say "stage 2 $reg done"
  done
}
stage3() {
  local SC=$O/chl_scenes.json
  [ -f $SC ] || $PY -I $R/runs/swarmwm/scripts/chl_select.py $R/runs/swarmwm/a5/subsets_full.json \
    $R/runs/swarmwm/data_audit/timebase_trainval_full.json $O >> $O/logs/chl_select.log 2>&1
  if [ ! -f $F/chl_labels.done ]; then
    waitres chl_labels 5500; say "chl_labels start (Li30, Lb30 x q3u, rand; 32 scenes)"
    COV2_SCENE_STRIDE=1 CHL_REGS=Li30,Lb30 CHL_SRC=q3u,rand CHL_OUT=$W/chan/labels A5_RX=c0.1 $PY -I chan_labels.py $W/det_train_full $O/tb_chl.json \
      $W/gt_full/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_full_m0.npz $W/w0/run1/objt_s0.pt \
      $O/runs/chl_labels.json --max_scenes 0 --procs $P --nboot 1 --arms O-OBJT > $O/logs/chl_labels.log 2>&1
    local rc=$? n=$(ls $W/chan/labels/chl_Li30_*.pkl.gz $W/chan/labels/chl_Lb30_*.pkl.gz 2>/dev/null | wc -l)
    say "chl_labels exit $rc ($n of 128 files)"
    [ "$n" -ge 128 ] && touch $F/chl_labels.done
  fi
  [ -f $F/chl_labels.done ] || { say "stage 3 closed loop skipped: labels incomplete"; return 1; }
  if [ ! -f $F/chl_train.done ]; then
    say "chl_train start"
    A5_THREADS=2 $PY -I chan_train.py $W/chan/labels $SC $W/a5/pair5_full $O/thresholds_x.json Li30,Lb30 \
      > $O/logs/chl_train.log 2>&1 && touch $F/chl_train.done
    say "chl_train exit $?"
  fi
  [ -f $F/chl_train.done ] || return 1
  for reg in Li30 Lb30; do
    for rl in Sx SABx S0x; do
      both $reg $rl $(thr_arms $rl $O/thresholds_x.json "d['thresholds']['$reg']['$rl']" -CH$reg-Vack)
    done
    say "stage 3 $reg done"
  done
}
stage4() {
  for reg in R0 Lb30; do
    for po in POs2 POh4 POv2 POw4; do
      for rl in SG SAB SLB; do
        both $reg $rl$po $(thr_arms $rl $RXT "d['thresholds']['$rl']" -CH$reg-Vack-$po)
      done
    done
    say "stage 4 $reg done"
  done
}
stage5() {
  for reg in R0 Lb30; do
    for v in SL0 SLG; do
      both $reg greedy$v $(for l in 0 0.00003 0.0001 0.0003; do echo greedy-objt-L$l-Rc0.1-Osn7-CH$reg-$v; done)
    done
    say "stage 5 $reg done"
  done
}
stage6() {   # Lb30A labels (queued last; closed loop not scheduled)
  [ -f $F/chl_labels_Lb30A.done ] && return 0
  waitres chl_labels_Lb30A 5500; say "chl_labels Lb30A start"
  COV2_SCENE_STRIDE=1 CHL_REGS=Lb30A CHL_SRC=q3u,rand CHL_OUT=$W/chan/labels A5_RX=c0.1 $PY -I chan_labels.py $W/det_train_full $O/tb_chl.json \
    $W/gt_full/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_full_m0.npz $W/w0/run1/objt_s0.pt \
    $O/runs/chl_labels_Lb30A.json --max_scenes 0 --procs $P --nboot 1 --arms O-OBJT > $O/logs/chl_labels_Lb30A.log 2>&1
  local n=$(ls $W/chan/labels/chl_Lb30A_*.pkl.gz 2>/dev/null | wc -l)
  say "chl_labels Lb30A exit $? ($n of 64 files)"
  [ "$n" -ge 64 ] && touch $F/chl_labels_Lb30A.done
}
say "ctl chain start (procs $P, stages $STAGES)"
for s in $STAGES; do stage$s; say "stage $s returned $?"; done
say "CTL DONE"
