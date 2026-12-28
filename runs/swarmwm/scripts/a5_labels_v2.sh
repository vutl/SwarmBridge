#!/bin/bash
# PAIR5 full-pool labels, version 2 (28/12): the version-1 files (a5_labels_full.sh, a5/pair5_full) were generated with the
# OBJ-T input normalisation of tracks_train_full_m0 instead of the statistics the network was trained with
# (predictive-receiver-model.md s9.11). Same scenes, source arms, seeds and code; the normalisation now comes from
# objt_s0_norm.npz (objt_norm.py). The 93 December scenes were generated with the right statistics and are not redone.
# Chunks: c47 (the 47 closed-loop scenes, used for offline / closed-loop comparison only, never for training), then the nested
# subsets 300, 500, 686. Per chunk: source logs (a5srclog.py -> $ACT), labels (a5labels.py -> $LAB), completeness check, flag.
# Version-1 files are kept. Resumable. usage: a5_labels_v2.sh [procs=6]   (launch hidden)
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/a5; A=$R/runs/swarmwm/data_audit
PY=/home/uservutl/envs/semcom-a/bin/python; P=${1:-6}; F=$O/labels_v2; ST=$F/status.log
ACT=$W/a5/actions_full_v2; LAB=$W/a5/pair5_full_v2; OLD=$W/a5/pair5; NORM=$W/w0/run1/objt_s0_norm.npz
ARMS="greedy-objt-L0-Rc0.1-Osn7 q3u-T9.21-Rc0.1 rand-P0.3-Rc0.1 a5-mlp_SC-T0.17633-Rc0.1"
mkdir -p $F/logs $ACT $LAB
say() { echo "$(date '+%F %T') $*" >> $ST; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1 A5_MODELS=$W/a5/models_round1
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json A5_RX=c0.1
unset OBJT_NORM
[ -f $NORM ] || { say "STOP: $NORM missing"; exit 2; }
cd $R/swarmbridge/experiments/swarmwm/w0
waitmem() {   # $1 name
  local n=0
  while true; do
    local mem=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
    [ "$mem" -ge $((1500 + 800 * P)) ] && return 0
    [ $((n % 6)) -eq 0 ] && say "waiting for memory before $1 (MemAvailable ${mem} MB)"
    n=$((n + 1)); sleep 300
  done
}
lists() {     # $1 chunk -> $F/tb_srclog_<chunk>.json, $F/tb_label_<chunk>.json (what is still missing); prints "<to log> <to label>"
  $PY -I - "$1" "$ARMS" "$ACT" "$LAB" "$OLD" "$O/subsets_full.json" "$A/timebase_trainval_full.json" "$F" <<'PYEOF'
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
z, arms, act, lab, old, subs, tbf, F = sys.argv[1:]
arms, act, lab, old, F = arms.split(), Path(act), Path(lab), Path(old), Path(F)
import prm_scale as PS
closed = PS.closed_loop_scenes()
ids = closed if z == "c47" else [i for i in json.load(open(subs))["subsets"][z] if i not in set(closed)]
tb = json.load(open(tbf))
names = ["scene_%04d" % i for i in ids]
dec = lambda n: all((old / f"pair5_{a}_{n}.pkl.gz").exists() for a in arms)
need_lab = [n for n in names if not dec(n) and not all((lab / f"pair5_{a}_{n}.pkl.gz").exists() for a in arms)]
need_log = [n for n in need_lab if not all((act / f"{n}_{a}.json").exists() for a in arms)]
assert all(n in tb for n in names)
json.dump({n: tb[n] for n in need_log}, open(F / f"tb_srclog_{z}.json", "w"))
json.dump({n: tb[n] for n in need_lab}, open(F / f"tb_label_{z}.json", "w"))
print(len(need_log), len(need_lab))
PYEOF
}
REST="$W/gt_full/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_full_m0.npz $W/w0/run1/objt_s0.pt"
say "a5 labels v2 start (procs $P)"
for Z in c47 300 500 686; do
  [ -f $F/$Z.done ] && continue
  read NLOG NLAB <<< "$(lists $Z)"; say "chunk $Z: $NLOG scenes to log, $NLAB to label"
  if [ "${NLOG:-x}" != 0 ]; then
    waitmem "srclog $Z"; say "srclog $Z start"
    PLAN_OUT=$ACT $PY -I a5srclog.py $W/det_train_full $F/tb_srclog_$Z.json $REST $F/srclog_$Z.json --max_scenes 0 --procs $P \
      --nboot 1 --arms $ARMS > $F/logs/srclog_$Z.log 2>&1
    say "srclog $Z exit $?"
  fi
  read NLOG NLAB <<< "$(lists $Z)"; [ "$NLOG" = 0 ] || { say "STOP: $NLOG scenes of $Z without source logs"; exit 3; }
  if [ "$NLAB" != 0 ]; then
    waitmem "labels $Z"; say "labels $Z start"
    A5_SRC=$ACT A5_OUT=$LAB A5_REUSE=$OLD A5_ARMS=$(echo $ARMS | tr ' ' ',') $PY -I a5labels.py $W/det_train_full $F/tb_label_$Z.json \
      $REST $F/labels_$Z.json --max_scenes 0 --procs $P --nboot 1 --arms O-OBJT > $F/logs/labels_$Z.log 2>&1
    say "labels $Z exit $?"
  fi
  read NLOG NLAB <<< "$(lists $Z)"
  grep -q "OBJ-T normalisation from objt_s0_norm.npz" $F/logs/labels_$Z.log || { say "STOP: $Z was not run with the stored normalisation"; exit 4; }
  [ "$NLAB" = 0 ] && touch $F/$Z.done && say "chunk $Z DONE ($(ls $LAB | grep -c 'pkl.gz$') files)" || { say "STOP: $NLAB scenes of $Z unlabelled (relaunch resumes)"; exit 3; }
done
say "A5 LABELS V2 DONE"
