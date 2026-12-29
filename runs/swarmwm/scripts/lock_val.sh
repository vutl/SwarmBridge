#!/bin/bash
# Driver of the locked validation run (validation-lock.md). Arms, models and environment come from the manifest (lock_manifest.py) only.
#   check <manifest>                       hashes, arms per rule, lock line; runs nothing
#   repro <manifest> [scene index=0] [procs=3]   DEVELOPMENT scene (out-of-fold set): two arms per rule through this driver must equal the stored
#                                          development records bit by bit (models, code and environment are the ones that gave the reported results)
#   devstats <manifest> [nboot=10000] [procs=4]   the statistics on the stored out-of-fold development records of the same rules (rehearsal; simulates nothing)
#   run   <manifest> [procs=6] [regimes=R0]      VALIDATION. Refuses unless validation-lock.md has the line
#                                          "LOCKED <date> <commit> manifest <sha256 of the manifest>" and every hash agrees. Resumable per rule.
#   stats <manifest>                       lock_stats.py on the fresh scenes (primary), exposed scenes and all 147
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; PY=/home/uservutl/envs/semcom-a/bin/python
MODE=$1; M=$2; O=$R/runs/swarmwm/prm/lock; WD=$W/prm/lock; ST=$O/status.log; LOCK=$R/reports/phases/2026-12-15_cisdm/validation-lock.md
mkdir -p $O/logs $O/flags $WD/dumps $WD/actions $WD/repro
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1 OMP_NUM_THREADS=1 PLAN_VALID=$R/runs/swarmwm/planning3/validity.json CHAN_MODELS=$W/chan/models PRM_CH=R0
unset OBJT_NORM COV2_SCENE_KEEP COV2_SCENE_OFFSETS COV2_SCENE_OFFSET PRM_PARR_CH
cd $R/swarmbridge/experiments/swarmwm/w0
say() { echo "$(date '+%F %T') lock_val $MODE: $*" | tee -a $ST; }
mf() { $PY -I lock_manifest.py "$@"; }
DEV="$W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt"
VAL="$W/det_val_full $R/runs/swarmwm/data_audit/timebase_trainval_full.json $W/gt_full/gt_tracks_val.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt"
RULES=$(mf list $M) || exit 1
refdump() {   # development dump that holds the out-of-fold records of a rule
  case $1 in S) [ "$2" = 93 ] && echo $W/rxb/closed_oof.pkl.gz || echo $W/prm/v2n/dumps/closed_R0_oof_v2s_S.pkl.gz;;
    exist|age|cov|life|q3u|greedy|nocomm) echo $W/a5/gen_oof.pkl.gz;; etsi) echo $W/etsi/dumps/closed_R0_oof.pkl.gz;;
    q3uSLG110|q3ucSLG110|greedySLG) echo $W/chan/ctl/dumps/ctl_R0_oof_$1.pkl.gz;;
    *) local f=$($PY -I -c "import json; print(json.load(open('$M'))['rules']['$1']['arms_from'].format(reg='R0'))"); echo $W/$(dirname $f)/dumps/$(basename $f).pkl.gz;; esac; }
case $MODE in
check)
  mf verify $M; for r in $RULES; do echo "$r: $(mf arms $M $r R0 | wc -w) arms | $(mf env $M $r)"; done
  grep -n "^LOCKED" $LOCK || echo "not locked: 'run' would refuse";;
repro)
  S=${3:-0}; P=${4:-3}; TR=$($PY -I -c "import json; print(json.load(open('$M'))['training_scenes'])"); : > $WD/repro/result.txt
  name=$($PY -I -c "
import json, numpy as np
tb=json.load(open('$R/runs/swarmwm/data_audit/timebase_trainval.json')); g=np.load('$W/gt/gt_tracks_train.npz')['a'][:,0]
n=[x for x in sorted(f'scene_{int(s):04d}' for s in np.unique(g)) if x in tb]; print(sorted(set().union(*[n[o::12] for o in (3,6,9)]))[$S])")
  say "scene $S $name, training set $TR"
  one() { local r=$1 all=($(mf arms $M $1 R0)); local n=${#all[@]}; local a="${all[0]} ${all[$((n - 1))]}"
    env $(mf env $M $r) COV2_SCENE_STRIDE=12 COV2_SCENE_OFFSETS=3,6,9 COV2_SCENE_KEEP=$name PLAN_OUT=$WD/repro/actions \
      $PY -I planning3.py $DEV $WD/repro/$r.json --max_scenes 0 --procs 1 --nboot 1 --dump $WD/repro/$r.pkl.gz --arms $(echo $a | tr ' ' '\n' | sort -u) > $WD/repro/$r.log 2>&1
    mf repro $M $r $WD/repro/$r.pkl.gz $S $(refdump $r $TR) >> $WD/repro/result.txt 2>&1 || echo "FAILED $r" >> $WD/repro/result.txt; }
  export -f one mf refdump; export M R W WD PY S TR name DEV
  printf '%s\n' $RULES | xargs -P $P -I{} bash -c 'one {}'
  cp $WD/repro/result.txt $O/repro_$TR.txt; say "repro done: $(grep -c identical $O/repro_$TR.txt) identical, $(grep -c 'DIFFERENT\|FAILED\|Error' $O/repro_$TR.txt) not";;
run)
  P=${3:-6}; REGS=${4:-R0}; h=$(sha256sum $M | cut -d' ' -f1)
  grep -q "^LOCKED .* manifest $h" $LOCK || { say "REFUSED: no lock line for this manifest"; exit 9; }
  mf verify $M > $O/logs/verify.log 2>&1 || { say "REFUSED: hashes differ, see logs/verify.log"; exit 9; }
  export COV2_SCENE_STRIDE=1; say "start (procs $P, regimes $REGS, manifest $h)"
  for reg in ${REGS//,/ }; do for r in $RULES; do
    k=val_${reg}_$r; [ -f $O/flags/$k.done ] && continue; a=$(mf arms $M $r $reg); [ -z "$a" ] && { say "$k: no arms in the manifest"; continue; }
    say "$k start ($(echo $a | wc -w) arms)"
    env $(mf env $M $r) PLAN_OUT=$WD/actions/$reg $PY -I planning3.py $VAL $WD/$k.json --max_scenes 0 --procs $P --nboot 1 --dump $WD/dumps/$k.pkl.gz --arms $a > $WD/$k.log 2>&1
    rc=$?; say "$k exit $rc"; [ $rc -eq 0 ] && $PY -I -c "
import gzip, pickle, sys
d = pickle.load(gzip.open('$WD/dumps/$k.pkl.gz', 'rb')); sys.exit(0 if sorted(d) == list(range(147)) and all(a in d[s] for s in d for a in '''$a'''.split()) else 3)" && touch $O/flags/$k.done || say "$k NOT flagged"
  done; done; say DONE;;
devstats)
  NB=${3:-10000}; P=${4:-4}; TR=$($PY -I -c "import json; print(json.load(open('$M'))['training_scenes'])"); D=""; FAM=""; C=""; PR=""
  for r in $RULES; do f=$(refdump $r $TR); [[ ",$D," == *",$f,"* ]] || D="$D,$f"
    IFS='|' read fam priv mdl <<< "$($PY -I -c "
import json, sys; sys.path.insert(0, '.')
from plan2_analyse import family
r=json.load(open('$M'))['rules']['$r']; print(family(r['arms']['R0'][0]), r['private'], r['models'], sep='|')")"; FAM="$FAM,$r=$fam"
    [ $priv = False ] && [ "$mdl" = None ] && [ $r != nocomm ] && C="$C,$r"; [ $r = ABPRMgAp ] || [ $r = nocomm ] || PR="$PR,ABPRMgAp:$r"; done
  for x in 1 2; do [ -f $O/flags/low${x}_R0_oof.done ] && D="$D,$WD/dumps/low${x}_R0_oof.pkl.gz"; done
  $PY -I lock_stats.py $O/devstats_$TR.json ${D#,} --fam "${FAM#,}" --choose "access=${C#,}" --tests ABPRMgAp:ABPRMg,ABPRMgAp:access,ABPRMgAp:greedy --pairs "${PR#,}" \
    --tost ABPRMgAp:ABPRMgBt --nboot $NB --procs $P > $O/logs/devstats_$TR.log 2>&1; say "devstats $TR exit $?";;
stats)
  D=""; FAM=""; for r in $RULES; do f=$WD/dumps/val_R0_$r.pkl.gz; [ -f $O/flags/val_R0_$r.done ] || { say "missing $r"; exit 2; }; D="$D,$f"
    FAM="$FAM,$r=$($PY -I -c "
import json, sys; sys.path.insert(0, '.')
from plan2_analyse import family
print(family(json.load(open('$M'))['rules']['$r']['arms']['R0'][0]))")"; done
  C=$($PY -I -c "import json; print(json.load(open('$M'))['comparator']['rule'])"); PR=""; for r in $RULES; do [ $r = ABPRMgAp ] || [ $r = nocomm ] || PR="$PR,ABPRMgAp:$r"; done
  $PY -I -c "import json; json.dump(json.load(open('$M'))['scenes'], open('$WD/scenes.json', 'w'))"
  for s in fresh exposed all; do $PY -I lock_stats.py $O/val_R0_$s.json ${D#,} --fam "${FAM#,}" --scenes $WD/scenes.json:$s --tests ABPRMgAp:ABPRMg,ABPRMgAp:$C,ABPRMgAp:greedy \
    --pairs "${PR#,}" --tost ABPRMgAp:ABPRMgBt --nboot 10000 --procs 4 > $O/logs/val_R0_$s.log 2>&1; say "stats $s exit $?"; done;;
*) echo "check | repro | devstats | run | stats"; exit 1;;
esac
