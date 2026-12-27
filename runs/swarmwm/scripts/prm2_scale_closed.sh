#!/bin/bash
# Closed loop of the label-scaled PRM rules (prm_deploy.py; predictive-receiver-model.md s9.5, label-scaling.md s9).
# Question: offline, S+AB+PRMg rises from 0.194 to 0.364 utility per decision when the training scenes go from 93 to ~602
# (runs/swarmwm/prm/v2/scale/offline_scale.json, scaling_E) while the extra value of z shrinks; the deployed ABPRMg / HYB2 of
# prm2_closed.sh were trained on the 93 December scenes only. Does the scale-up change the closed loop?
#   train    prm_deploy.py train full (all 639 pool scenes of the prm_scale cache, 47 closed-loop scenes excluded) and n93c
#            (the 93 December scenes through the same code path, control); rules AB2 [S,AB] (new), ABPRMg, HYB2
#            -> $WD/models_<set>, $O/thresholds_<set>.json (5 rates, prm_policy.train2 threshold rule)
#   compare  prm_deploy.py compare n93c: new n93c models vs the frozen models of prm2_closed.sh (prediction and threshold
#            differences, decision agreement). `differ_rules` decides whether n93c ABPRMg / HYB2 are run in the closed loop
#            (N93C_ALL=1 forces them): when the models are identical to the frozen ones their closed loop is the frozen one.
#   closed   arms a5-prm_<RULE><Full|N93>-T<thr>-Rc0.1-CH<reg>-Vack (5 thresholds per rule; AB2Full ABPRMgFull HYB2Full AB2N93
#            [ABPRMgN93 HYB2N93]), regimes R0, Li30, Lb30 (models trained on R0 rows and regime-blind under Li30 / Lb30,
#            as the frozen ones), design (12 scenes) then oof (35 scenes). prm_policy.action serves them (suffix -> design
#            rule, PRM_MODELS = models of the set).
#   report   chan_report.py (1000 resamples, messages only and with ACK bits) against S, SAB, SC, q3u, greedy (R0 only,
#            if its dumps exist) and the FROZEN ABPRMg / HYB2 of prm2_closed.sh. Family names: <RULE>_full, <RULE>_n93c (this
#            chain), ABPRMg_frozen, HYB2_frozen (prm2_closed.sh). Pairs: ABPRMg_full - ABPRMg_frozen, HYB2_full - ABPRMg_full,
#            ABPRMg_full - AB2_full, AB2_full - SAB, SC - HYB2_full, every full rule - q3u, and further control pairs.
# A report is written when every chunk of the (regime, tag) it needs is flagged (own chunks, the frozen chunks of
# prm2_closed.sh, the chan chunks S SAB SC Sack q3uack); a missing external chunk skips the report (logged) and a final pass
# retries once; nothing waits for another chain. Resumable: every stage has a flag in $O/flags, closed-loop chunks have their
# own dump and a completeness check.
# Gate before every python stage: MemAvailable >= 3 GB + 1 GB x procs (training: 1.5 GB + 2.9 GB x jobs) and >= 4.5 GB, and
# at most 18 - procs busy python workers (CPU > 30%), re-checked every 5 min. Existing chains are not touched.
# Training uses ONE fit process by default (memory is the tight resource: the HYB2 fit alone peaks at 2.8 GB); raise `jobs` to 2
# when MemAvailable allows (the full set then needs 7.3 GB free).
# usage: prm2_scale_closed.sh [procs=3] [jobs=1] ; DRY=1: print the commands / arm names / report arguments, run nothing.
#        (launch hidden: runs/swarmwm/scripts/launch_hidden.ps1)
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm
O=${O:-$R/runs/swarmwm/prm/v2/scale_closed}; WD=${WD:-$W/prm/v2_scale_closed}
RV2=${RV2:-$R/runs/swarmwm/prm/v2}; WV2=${WV2:-$W/prm/v2}          # frozen models / closed-loop results of prm2_closed.sh
PY=/home/uservutl/envs/semcom-a/bin/python; P=${1:-3}; J=${2:-1}; DRY=${DRY:-0}; N93C_ALL=${N93C_ALL:-0}
F=$O/flags; ST=$O/status.log; CF=$R/runs/swarmwm/chan/flags
TRAIN_MB=${TRAIN_MB:-2900}                  # per fit process: measured peak of prm_deploy.py on the full set 2.35 GB (stage A), 2.79 GB (HYB2)
mkdir -p $F $O/logs $WD/dumps $WD/actions
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1 COV2_SCENE_STRIDE=12
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json RXB_MODELS=$W/rxb/models CHAN_MODELS=$W/chan/models
export PRM_OUT=$W/prm/feats_v2 PRM_CH=R0
cd $R/swarmbridge/experiments/swarmwm/w0
COMMON="$W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt"
SFX_full=Full; SFX_n93c=N93
say() { echo "$(date '+%F %T') $*" >> $ST; [ "$DRY" = 1 ] && echo "# $*"; }
waitres() {   # $1 name, $2 procs (default 1), $3 MB per process (default 1000), $4 fixed MB (default 3000)
  [ "$DRY" = 1 ] && return 0
  local n=0 p=${2:-1} m=${3:-1000} b=${4:-3000}
  while true; do
    local mem=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
    local np=$(ps -u uservutl -o pcpu=,comm= | awk '$2 ~ /python/ && $1 > 30' | wc -l)
    if [ "$mem" -ge $((b + m * p)) ] && [ "$mem" -ge 4500 ] && [ "$np" -le $((18 - p)) ]; then return 0; fi
    [ $((n % 6)) -eq 0 ] && say "waiting for resources before $1 (MemAvailable ${mem} MB, busy python workers $np)"
    n=$((n + 1)); sleep 300
  done
}
have_flag() { [ "$DRY" = 1 ] || [ -f "$1" ]; }       # DRY: pretend every flag exists
thr_arms() {   # $1 set, $2 base rule, $3 regime -> arm names of the five thresholds
  local sfx=SFX_$1
  $PY -I -c "
import json; t=json.load(open('$O/thresholds_$1.json'))['thresholds']['$2']
print(' '.join('a5-prm_$2${!sfx}-T'+('%.5g'%v).replace('-','n')+'-Rc0.1-CH$3-Vack' for v in t if v is not None))"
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
train_set() {  # $1 set
  local s=$1
  [ -f $F/train_$s.done ] && [ "$DRY" != 1 ] && return 0
  if [ "$DRY" = 1 ]; then echo "PRM_JOBS=$J $PY -I prm_deploy.py train $s --out $WD/models_$s --thr $O/thresholds_$s.json"; return 0; fi
  waitres "train $s" $J $TRAIN_MB 1500; say "train $s start (jobs $J)"
  PRM_JOBS=$J $PY -I prm_deploy.py train $s --out $WD/models_$s --thr $O/thresholds_$s.json > $O/logs/train_$s.log 2>&1
  local rc=$?; say "train $s exit $rc"
  for f in stage_a AB2 ABPRMg HYB2; do [ -f $WD/models_$s/$f.pkl ] || rc=5; done
  [ -f $O/thresholds_$s.json ] || rc=5
  [ $rc -eq 0 ] && touch $F/train_$s.done || { say "STOP: train $s failed (see logs/train_$s.log)"; exit $rc; }
}
compare_n93c() {
  if [ "$DRY" = 1 ]; then echo "$PY -I prm_deploy.py compare n93c --models $WD/models_n93c --thr $O/thresholds_n93c.json --frozen $WV2/models --frozen_thr $RV2/thresholds.json --out $O/compare_n93c.json"; return 0; fi
  [ -f $F/compare_n93c.done ] && return 0
  waitres "compare n93c" 1 1500 1500; say "compare n93c start"
  $PY -I prm_deploy.py compare n93c --models $WD/models_n93c --thr $O/thresholds_n93c.json --frozen $WV2/models \
    --frozen_thr $RV2/thresholds.json --out $O/compare_n93c.json > $O/logs/compare_n93c.log 2>&1
  local rc=$?; say "compare n93c exit $rc"
  [ $rc -eq 0 ] && touch $F/compare_n93c.done || { say "STOP: compare n93c failed"; exit $rc; }
}
closed() {  # $1 regime, $2 tag, $3 set, $4 base rule
  local reg=$1 tag=$2 set=$3 rl=$4
  local key=closed_${reg}_${tag}_${set}_${rl} offs=0 ns=12
  [ "$tag" = oof ] && offs=3,6,9 && ns=35
  [ -f $F/$key.done ] && [ "$DRY" != 1 ] && return 0
  local arms=$(thr_arms $set $rl $reg)
  [ -z "$arms" ] && { say "$key skipped: no arms"; return 0; }
  if [ "$DRY" = 1 ]; then
    echo "[$key] PRM_MODELS=$WD/models_$set COV2_SCENE_OFFSETS=$offs PLAN_OUT=$WD/actions/${reg}_${tag} planning3.py ... $O/$key.json --procs $P --dump $WD/dumps/$key.pkl.gz --arms $arms"; return 0
  fi
  waitres $key $P
  say "$key start ($(echo $arms | wc -w) arms)"
  PRM_MODELS=$WD/models_$set COV2_SCENE_OFFSETS=$offs PLAN_OUT=$WD/actions/${reg}_${tag} \
    $PY -I planning3.py $COMMON $O/$key.json --max_scenes 0 --procs $P --nboot 5 --dump $WD/dumps/$key.pkl.gz --arms $arms \
    > $O/logs/$key.log 2>&1
  local rc=$?
  say "$key exit $rc"
  if [ $rc -eq 0 ] && check_dump $WD/dumps/$key.pkl.gz $ns $arms >> $O/logs/$key.log 2>&1; then touch $F/$key.done
  else say "$key NOT flagged (exit $rc or incomplete dump); continuing with the next chunk"; fi
}
report() {  # $1 regime, $2 tag. 0 = written / already there, 2 = skipped (an input chunk is missing)
  local reg=$1 tag=$2 V="-CH$1-Vack" J_="" D_="" FAM="" PAIRS="" have=" " REC="" AD=""
  [ -f $F/report_${reg}_${tag}.done ] && [ "$DRY" != 1 ] && return 0
  fam() { FAM="$FAM,$1=$2"; have="$have$1 "; }              # name, arm family
  pair() { case "$have" in *" $1 "*) case "$have" in *" $2 "*) PAIRS="$PAIRS,$1:$2";; esac;; esac; }
  # this chain's rows
  for sr in $SETRULES; do
    local set=${sr%%:*} rl=${sr##*:} sfx=SFX_${sr%%:*}
    have_flag $F/closed_${reg}_${tag}_${set}_${rl}.done || { say "report $reg $tag skipped: ${rl}_$set incomplete"; return 2; }
    J_="$J_,$O/closed_${reg}_${tag}_${set}_${rl}.json"; D_="$D_,$WD/dumps/closed_${reg}_${tag}_${set}_${rl}.pkl.gz"
    fam ${rl}_$set a5-prm_${rl}${!sfx}-Rc0.1$V
  done
  # frozen rows of prm2_closed.sh
  for rl in ABPRMg HYB2; do
    have_flag $RV2/flags/closed_${reg}_${tag}_$rl.done || { say "report $reg $tag skipped: frozen $rl chunk of prm2_closed.sh missing (rerun this chain later)"; return 2; }
    J_="$J_,$RV2/closed_${reg}_${tag}_$rl.json"; D_="$D_,$WV2/dumps/closed_${reg}_${tag}_$rl.pkl.gz"
    fam ${rl}_frozen a5-prm_${rl}-Rc0.1$V
  done
  # comparison rows
  if [ "$reg" = R0 ]; then
    if [ "$tag" = design ]; then local CD="$W/w0/planning3_p3base.pkl.gz $W/w0/planning3_p3a2.pkl.gz $W/rxb/closed_design.pkl.gz"
    else local CD="$W/a5/gen_oof.pkl.gz $W/rxb/closed_oof.pkl.gz"; fi
    for f in $CD $R/runs/swarmwm/rxb/matched_$tag.json; do
      [ "$DRY" = 1 ] || [ -f $f ] || { say "report $reg $tag skipped: R0 comparison input $f missing"; return 2; }; done
    J_="$J_,$R/runs/swarmwm/rxb/matched_$tag.json"; for f in $CD; do D_="$D_,$f"; done
    fam S a5-rxb_S-Rc0.1; fam SAB a5-rxb_SAB-Rc0.1; fam SC a5-rxb_SC-Rc0.1; fam greedy greedy-objt-Rc0.1-Osn7; fam q3u q3u-Rc0.1
    AD="$WD/actions/${reg}_${tag},$WV2/actions/${reg}_${tag}"
  else
    for c in S SAB SC Sack q3uack; do
      have_flag $CF/closed_${reg}_${tag}_$c.done || { say "report $reg $tag skipped: chan chunk $c missing"; return 2; }
      J_="$J_,$R/runs/swarmwm/chan/closed_${reg}_${tag}_$c.json"; D_="$D_,$W/chan/dumps/closed_${reg}_${tag}_$c.pkl.gz"
    done
    fam S a5-rxb_S-Rc0.1$V; fam SAB a5-rxb_SAB-Rc0.1$V; fam SC a5-rxb_SC-Rc0.1$V; fam q3u q3u-Rc0.1$V
    AD="$W/chan/actions/${reg}_${tag},$WD/actions/${reg}_${tag},$WV2/actions/${reg}_${tag}"
  fi
  # pairs (x:b = x - b): the requested ones first, then controls
  pair ABPRMg_full ABPRMg_frozen; pair HYB2_full ABPRMg_full; pair ABPRMg_full AB2_full; pair AB2_full SAB; pair SC HYB2_full
  for x in AB2_full ABPRMg_full HYB2_full; do pair $x q3u; done
  pair HYB2_full HYB2_frozen; pair HYB2_full ABPRMg_frozen; pair HYB2_full SAB; pair ABPRMg_full SAB; pair AB2_full S
  pair ABPRMg_frozen SAB; pair HYB2_frozen SAB; pair HYB2_frozen ABPRMg_frozen; pair SC ABPRMg_full; pair SC AB2_full
  pair AB2_n93c SAB; pair AB2_full AB2_n93c; pair ABPRMg_full ABPRMg_n93c; pair HYB2_full HYB2_n93c; pair ABPRMg_n93c ABPRMg_frozen
  pair HYB2_n93c HYB2_frozen; pair SAB S
  for x in AB2_full ABPRMg_full HYB2_full ABPRMg_frozen HYB2_frozen; do pair $x greedy; done
  for x in AB2_full ABPRMg_full HYB2_full ABPRMg_frozen HYB2_frozen AB2_n93c ABPRMg_n93c HYB2_n93c SAB; do
    case "$have" in *" $x "*) REC="$REC,$x";; esac; done
  local PT=$($PY -I -c "import json; print(json.load(open('$R/runs/swarmwm/rxb/matched_$tag.json'))['p_target'])")
  waitres "report $reg $tag" 2
  local ok=1
  for c in "" "--charge_ack"; do
    local out=$O/report_${reg}_${tag}$([ -n "$c" ] && echo _ack).json
    local lg=$O/logs/report_${reg}_${tag}$([ -n "$c" ] && echo _ack).log
    if [ "$DRY" = 1 ]; then
      echo "[report $reg $tag $c] chan_report.py scale_${reg}_$tag $out ${J_#,} ${D_#,} --p_target $PT --fam \"${FAM#,}\" --pairs \"${PAIRS#,}\" --recover \"${REC#,}\" --actions $AD --nboot 1000 --procs 2 $c"
      continue
    fi
    $PY -I chan_report.py scale_${reg}_$tag $out ${J_#,} ${D_#,} --p_target $PT --fam "${FAM#,}" --pairs "${PAIRS#,}" \
      --recover "${REC#,}" --actions $AD --nboot 1000 --procs 2 $c > $lg 2>&1
    local rc=$?; say "report $reg $tag $c exit $rc"; [ $rc -eq 0 ] || ok=0
  done
  [ "$DRY" != 1 ] && [ $ok = 1 ] && touch $F/report_${reg}_${tag}.done
  return 0
}
say "prm2 scale closed chain start (procs $P, jobs $J, DRY $DRY)"
# ---- cache check (built by prm_scale.py cache; read only here)
if [ "$DRY" != 1 ]; then
  $PY -I -c "
import json, sys
m = json.load(open('$W/prm/scale/cache/meta.json'))
print('cache scenes', m['n_scenes'], 'rows', m['n_rows'], 'complete', m['complete'])
sys.exit(0 if m['complete'] and m['n_scenes'] == 639 else 3)" >> $ST 2>&1 || { say "STOP: prm_scale cache missing or incomplete"; exit 3; }
fi
# ---- train both sets, compare the control with the frozen models
train_set n93c
compare_n93c
train_set full
N93_RULES="ABPRMg HYB2"
if [ "$DRY" != 1 ]; then
  N93_RULES=$($PY -I -c "import json; print(' '.join(json.load(open('$O/compare_n93c.json'))['differ_rules']))")
  [ "$N93C_ALL" = 1 ] && N93_RULES="ABPRMg HYB2"
  say "n93c rules differing from the frozen models (closed loop run): ${N93_RULES:-none}"
fi
SETRULES="full:AB2 full:ABPRMg full:HYB2 n93c:AB2"
for rl in $N93_RULES; do SETRULES="$SETRULES n93c:$rl"; done
# ---- closed loop and reports
SKIPPED=""
for reg in R0 Li30 Lb30; do
  for tag in design oof; do
    for sr in $SETRULES; do closed $reg $tag ${sr%%:*} ${sr##*:}; done
    report $reg $tag; [ $? -eq 2 ] && SKIPPED="$SKIPPED ${reg}_$tag"
  done
  say "prm2 scale closed $reg DONE"
done
for rt in $SKIPPED; do report ${rt%%_*} ${rt##*_}; [ $? -eq 2 ] && say "report $rt still incomplete: rerun this chain when its input chunks exist"; done
say "PRM2 SCALE CLOSED DONE"
