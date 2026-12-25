#!/bin/bash
# Lossy-regime PRM (predictive-receiver-model.md s9.5, first bullet). Regime-specific targets, models and closed loop.
# Waits for flags/chl_labels.done of ctl_closed.sh stage 3 (128 chl files: 32 scenes x {Li30, Lb30} x {q3u, rand}).
# Resumable: every stage has a flag in $O/flags; closed-loop chunks have their own dump and a completeness check.
#   feats    prm_cf.py with PRM_SRC=chl PRM_REG=<reg> on the 32 label scenes: PRM targets of the lossy PAIR labels
#            (history, candidate, utility share the regime channel; CHECK_N decisions per source are re-rolled to the scene
#            end and compared with the stored dU, the job fails on a mismatch) -> $WD/feats/prm2_<scene>_<reg>.npz
#   check    prm_lossy.py check: 32 label scenes disjoint from the 47 closed-loop scenes, every chl row joined
#   r0feats  (R0CTL=1, default) prm_cf.py PRM_SRC=pair5_full on the same 32 scenes: R0 inputs / targets / belief for the
#            @R0 control arms of the offline stage (without them only S@R0 = chan_train's S0x control is computed)
#   offline  prm_lossy.py offline <reg>: scene-grouped cross-validation, arms S, S+AB, S+AB+PRMg, S+AB+PRM,
#            S+AB+PRMg+PRM, S+C (privileged) + diagnostics, lossy-trained and R0-trained (@R0)
#   train    prm_lossy.py train <reg>: models $WD/models_<reg>, thresholds $O/thresholds_<reg>.json
#   closed   rules ABPRMg, HYB2, ABPRM2 (5 thresholds each, -Vack), design 12 + oof 35 scenes, Li30 then Lb30; models
#            trained on the regime (PRM_MODELS = models_<reg>, PRM_PARR_CH = <reg>); prm_policy.action serves them as it is
#   report   chan_report.py against S, SAB, SC, Sx, SABx, S0x, q3u rows (those whose chunks are flagged), messages only
#            and with ACK bits -> $O/report_<reg>_<tag>[_ack].json
# Gate before every python stage: MemAvailable >= 4.5 GB (feats: 3 GB + 1 GB per process) and at most 18 - procs busy
# python workers (CPU > 30%), re-checked every 5 min. Existing chains are not touched.
# usage: prm2_lossy.sh [procs=3] [jobs=3] [R0CTL=1]      (launch hidden: runs/swarmwm/scripts/launch_hidden.ps1)
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/prm/lossy; WD=$W/prm/lossy
PY=/home/uservutl/envs/semcom-a/bin/python; P=${1:-3}; J=${2:-3}; R0CTL=${3:-1}
F=$O/flags; ST=$O/status.log; CF=$R/runs/swarmwm/chan/flags; XF=$R/runs/swarmwm/chan/ctl/flags
CTL=$R/runs/swarmwm/chan/ctl; REGS="Li30 Lb30"; RULES="ABPRMg HYB2 ABPRM2"
mkdir -p $F $O/logs $WD/feats $WD/feats_r0 $WD/dumps $WD/actions
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1 COV2_SCENE_STRIDE=12
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json A5_RX=c0.1 RXB_MODELS=$W/rxb/models CHAN_MODELS=$W/chan/models
export CHL_OUT=$W/chan/labels PRM_OUT=$WD/feats PRML_RES=$O PRML_R0=$WD/feats_r0 PRML_PAIR=$W/a5/pair5_full
cd $R/swarmbridge/experiments/swarmwm/w0
FULL="$W/det_train_full $CTL/tb_chl.json $W/gt_full/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_full_m0.npz $W/w0/run1/objt_s0.pt"
COMMON="$W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt"
say() { echo "$(date '+%F %T') $*" >> $ST; }
waitres() {   # $1 name, $2 procs (default 1)
  local n=0 p=${2:-1}
  while true; do
    local mem=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
    local np=$(ps -u uservutl -o pcpu=,comm= | awk '$2 ~ /python/ && $1 > 30' | wc -l)
    if [ "$mem" -ge $((3000 + 1000 * p)) ] && [ "$mem" -ge 4500 ] && [ "$np" -le $((18 - p)) ]; then return 0; fi
    [ $((n % 6)) -eq 0 ] && say "waiting for resources before $1 (MemAvailable ${mem} MB, busy python workers $np)"
    n=$((n + 1)); sleep 300
  done
}
thr_arms() {   # $1 regime, $2 rule -> arm names of the five thresholds
  $PY -I -c "
import json; t=json.load(open('$O/thresholds_$1.json'))['thresholds']['$2']
print(' '.join('a5-prm_$2-T'+('%.5g'%v).replace('-','n')+'-Rc0.1-CH$1-Vack' for v in t if v is not None))"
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
closed() {  # $1 regime, $2 tag, $3 rule, rest arms
  local reg=$1 tag=$2 rl=$3; shift 3
  local key=closed_${reg}_${tag}_${rl} offs=0 ns=12
  [ "$tag" = oof ] && offs=3,6,9 && ns=35
  [ -f $F/$key.done ] && return 0
  [ $# -eq 0 ] && { say "$key skipped: no arms"; return 0; }
  waitres $key $P
  say "$key start ($# arms)"
  PRM_MODELS=$WD/models_$reg PRM_PARR_CH=$reg COV2_SCENE_OFFSETS=$offs PLAN_OUT=$WD/actions/${reg}_${tag} \
    $PY -I planning3.py $COMMON $O/$key.json --max_scenes 0 --procs $P --nboot 5 --dump $WD/dumps/$key.pkl.gz --arms "$@" \
    > $O/logs/$key.log 2>&1
  local rc=$?
  say "$key exit $rc"
  if [ $rc -eq 0 ] && check_dump $WD/dumps/$key.pkl.gz $ns "$@" >> $O/logs/$key.log 2>&1; then touch $F/$key.done
  else say "$key NOT flagged (exit $rc or incomplete dump); continuing with the next chunk"; fi
}
report() {  # $1 regime, $2 tag
  local reg=$1 tag=$2 V="-CH$1-Vack" J_="" D_="" FAM="" PAIRS="" have=" "
  [ -f $F/report_${reg}_${tag}.done ] && return 0
  for rl in $RULES; do [ -f $F/closed_${reg}_${tag}_$rl.done ] || { say "report $reg $tag skipped: $rl incomplete"; return 0; }; done
  for c in S SAB SC Sack q3uack; do
    [ -f $CF/closed_${reg}_${tag}_$c.done ] || { say "report $reg $tag skipped: chan chunk $c missing"; return 0; }; done
  local PT=$($PY -I -c "import json; print(json.load(open('$R/runs/swarmwm/rxb/matched_$tag.json'))['p_target'])")
  for c in S SAB SC Sack q3uack SLB; do      # SLB optional
    if [ -f $CF/closed_${reg}_${tag}_$c.done ]; then
      J_="$J_,$R/runs/swarmwm/chan/closed_${reg}_${tag}_$c.json"; D_="$D_,$W/chan/dumps/closed_${reg}_${tag}_$c.pkl.gz"; fi
  done
  fam() { FAM="$FAM,$1=$2"; have="$have$1 "; }          # name, arm family
  fam S a5-rxb_S-Rc0.1$V; fam SAB a5-rxb_SAB-Rc0.1$V; fam SC a5-rxb_SC-Rc0.1$V; fam q3u q3u-Rc0.1$V
  [ -f $CF/closed_${reg}_${tag}_SLB.done ] && fam SLB a5-rxb_SLB-Rc0.1$V
  for rl in Sx SABx S0x; do      # channel-adapted scorers of ctl_closed.sh stage 3, if their chunk is flagged
    if [ -f $XF/ctl_${reg}_${tag}_$rl.done ]; then
      J_="$J_,$CTL/runs/ctl_${reg}_${tag}_$rl.json"; D_="$D_,$W/chan/ctl/dumps/ctl_${reg}_${tag}_$rl.pkl.gz"
      fam $rl a5-rxb_$rl-Rc0.1$V
    else say "report $reg $tag: ctl chunk $rl not flagged (row omitted)"; fi
  done
  for rl in $RULES; do
    J_="$J_,$O/closed_${reg}_${tag}_$rl.json"; D_="$D_,$WD/dumps/closed_${reg}_${tag}_$rl.pkl.gz"; fam $rl a5-prm_$rl-Rc0.1$V
  done
  pair() { case "$have" in *" $1 "*) case "$have" in *" $2 "*) PAIRS="$PAIRS,$1:$2";; esac;; esac; }
  for a in $RULES; do for b in S SAB Sx SABx S0x q3u; do pair $a $b; done; done
  pair HYB2 ABPRMg; pair ABPRM2 ABPRMg; pair SABx Sx; pair SABx S0x; pair Sx S0x; pair SABx SAB; pair SC HYB2; pair SC SABx
  local REC=""; for x in $RULES SAB Sx SABx S0x; do case "$have" in *" $x "*) REC="$REC,$x";; esac; done
  local AD=$W/chan/actions/${reg}_${tag},$W/chan/ctl/actions/${reg}_${tag},$WD/actions/${reg}_${tag}
  waitres "report $reg $tag" 2
  local ok=1
  for c in "" "--charge_ack"; do
    local out=$O/report_${reg}_${tag}$([ -n "$c" ] && echo _ack).json
    $PY -I chan_report.py prm2lossy_${reg}_$tag $out ${J_#,} ${D_#,} --p_target $PT --fam "${FAM#,}" --pairs "${PAIRS#,}" \
      --recover "${REC#,}" --actions $AD --nboot 1000 --procs 2 $c \
      > $O/logs/report_${reg}_${tag}$([ -n "$c" ] && echo _ack).log 2>&1
    local rc=$?; say "report $reg $tag $c exit $rc"; [ $rc -eq 0 ] || ok=0
  done
  [ $ok = 1 ] && touch $F/report_${reg}_${tag}.done
}
say "prm2 lossy chain start (procs $P, jobs $J, R0CTL $R0CTL)"
until [ -f $XF/chl_labels.done ]; do sleep 300; done
say "chl_labels.done found"
# ---- feats: PRM targets of the lossy labels (one prm_cf run per regime, resumable per scene)
for reg in $REGS; do
  [ -f $F/feats_$reg.done ] && continue
  waitres "feats $reg" $P; say "feats $reg start"
  COV2_SCENE_STRIDE=1 PRM_SRC=chl PRM_REG=$reg $PY -I prm_cf.py $FULL $WD/feats/summary_$reg.json --max_scenes 0 --procs $P --nboot 1 --arms O-OBJT \
    > $O/logs/feats_$reg.log 2>&1
  rc=$?; N=$(ls $WD/feats/prm2_scene_*_$reg.npz 2>/dev/null | wc -l)
  say "feats $reg exit $rc ($N of 32 files)"
  if [ $rc -eq 0 ] && [ "$N" -ge 32 ]; then touch $F/feats_$reg.done; else say "STOP feats $reg"; exit 3; fi
done
if [ ! -f $F/check.done ]; then
  $PY -I prm_lossy.py check $REGS > $O/logs/check.log 2>&1; rc=$?; say "check exit $rc"
  [ $rc -eq 0 ] && touch $F/check.done || { say "STOP: check failed (see logs/check.log)"; exit $rc; }
fi
# ---- R0 control inputs (optional)
if [ "$R0CTL" = 1 ] && [ ! -f $F/r0feats.done ]; then
  waitres r0feats $P; say "r0feats start"
  COV2_SCENE_STRIDE=1 PRM_SRC=pair5_full PRM_PAIR=$W/a5/pair5_full PRM_ACT=$R/runs/swarmwm/a5/actions_full PRM_OUT=$WD/feats_r0 PRM_CH=R0 \
    $PY -I prm_cf.py $FULL $WD/feats_r0/summary.json --max_scenes 0 --procs $P --nboot 1 --arms O-OBJT > $O/logs/r0feats.log 2>&1
  rc=$?; N=$(ls $WD/feats_r0/prm2_scene_[0-9][0-9][0-9][0-9].npz 2>/dev/null | wc -l)
  say "r0feats exit $rc ($N of 32 files)"
  [ $rc -eq 0 ] && [ "$N" -ge 32 ] && touch $F/r0feats.done || say "r0feats failed: offline continues with S@R0 only"
fi
# ---- offline and deployment models
for reg in $REGS; do
  if [ ! -f $F/offline_$reg.done ]; then
    waitres "offline $reg" $J; say "offline $reg start (jobs $J)"
    PRM_JOBS=$J $PY -I prm_lossy.py offline $reg > $O/logs/offline_$reg.log 2>&1; rc=$?; say "offline $reg exit $rc"
    [ $rc -eq 0 ] && touch $F/offline_$reg.done || say "offline $reg FAILED (continuing with train)"
  fi
  if [ ! -f $F/train_$reg.done ]; then
    waitres "train $reg" $J; say "train $reg start"
    PRM_JOBS=$J PRM_MODELS=$WD/models_$reg PRM_THR=$O/thresholds_$reg.json $PY -I prm_lossy.py train $reg \
      > $O/logs/train_$reg.log 2>&1; rc=$?; say "train $reg exit $rc"
    [ $rc -eq 0 ] && touch $F/train_$reg.done || { say "STOP: train $reg failed"; exit $rc; }
  fi
done
# ---- closed loop and reports
for reg in $REGS; do
  for tag in design oof; do
    for rl in $RULES; do closed $reg $tag $rl $(thr_arms $reg $rl); done
    report $reg $tag
  done
  say "prm2 lossy $reg DONE"
done
say "PRM2 LOSSY DONE"
