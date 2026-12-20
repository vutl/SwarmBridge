#!/bin/bash
# A5 label scaling (workplan 2026-12-21 s2): PAIR5 labels for the nested train subset of size Z (140/300/500/686,
# runs/swarmwm/a5/subsets_full.json), four source arms as the row-1 labels:
#   greedy-objt-L0-Rc0.1-Osn7, q3u-T9.21-Rc0.1, rand-P0.3-Rc0.1, a5-mlp_SC-T0.17633-Rc0.1 (models_round1).
# Inputs: full-pool caches of uav3d_full_cpu.sh (det_train_full, gt_full, timebase_trainval_full, tracks_train_full_m0;
# waits for full_flags/tracks_train.done). The 93 row-1 scenes labelled in December (~/work/swarmwm/a5/pair5) are reused.
# Steps (resumable; scene lists are rebuilt from what exists on every start):
#   1. source logs  a5srclog.py (planning3 harness, stable seed = scene number) -> runs/swarmwm/a5/actions_full
#   2. labels       a5labels.py (a5fast, one scene build for all arms, atomic per-(scene,arm) files)
#                   -> ~/work/swarmwm/a5/pair5_full
# Val and test scenes never enter (subsets are train-only). usage: a5_labels_full.sh <size> [procs=10]
# Launch hidden: launch_hidden.ps1 "bash /mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/scripts/a5_labels_full.sh 300 10"
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/a5; A=$R/runs/swarmwm/data_audit
PY=/home/uservutl/envs/semcom-a/bin/python; Z=$1; P=${2:-10}; F=$O/labels_full; ST=$F/status.log
ACT=$O/actions_full; LAB=$W/a5/pair5_full; OLD=$W/a5/pair5
ARMS="greedy-objt-L0-Rc0.1-Osn7 q3u-T9.21-Rc0.1 rand-P0.3-Rc0.1 a5-mlp_SC-T0.17633-Rc0.1"
mkdir -p $F $ACT $LAB $O/logs
say() { echo "$(date '+%F %T') $*" >> $ST; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1 A5_MODELS=$W/a5/models_round1
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json A5_RX=c0.1
cd $R/swarmbridge/experiments/swarmwm/w0
say "size $Z procs $P: waiting for full-pool W0 tracks (tracks_train.done)"
until [ -f $W/full_flags/tracks_train.done ]; do sleep 300; done
# scene lists: srclog = subset scenes without all four labels and without all four source logs; label = without labels
$PY -I - "$Z" "$ARMS" "$ACT" "$LAB" "$OLD" "$O/subsets_full.json" "$A/timebase_trainval_full.json" "$F" >> $ST 2>&1 <<'PYEOF'
import json, sys
from pathlib import Path
z, arms, act, lab, old, subs, tbf, F = sys.argv[1:]
arms = arms.split(); act, lab, old, F = Path(act), Path(lab), Path(old), Path(F)
tb = json.load(open(tbf))
names = ["scene_%04d" % i for i in json.load(open(subs))["subsets"][z]]
labelled = lambda n: all((lab / f"pair5_{a}_{n}.pkl.gz").exists() or (old / f"pair5_{a}_{n}.pkl.gz").exists() for a in arms)
logged = lambda n: all((act / f"{n}_{a}.json").exists() for a in arms)
need_lab = [n for n in names if not labelled(n)]
need_log = [n for n in need_lab if not logged(n)]
miss = [n for n in need_lab if n not in tb]
assert not miss, f"scenes missing from the full timebase: {miss[:5]}"
json.dump({n: tb[n] for n in need_log}, open(F / f"tb_srclog_{z}.json", "w"))
json.dump({n: tb[n] for n in need_lab}, open(F / f"tb_label_{z}.json", "w"))
print(f"size {z}: {len(names)} scenes, {len(names) - len(need_lab)} labelled, {len(need_log)} to log, {len(need_lab)} to label")
PYEOF
COMMON="$W/det_train_full"
REST="$W/gt_full/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_full_m0.npz $W/w0/run1/objt_s0.pt"
if [ "$($PY -I -c "import json; print(len(json.load(open('$F/tb_srclog_$Z.json'))))")" != "0" ]; then
  say "srclog start"
  PLAN_OUT=$ACT $PY -I a5srclog.py $COMMON $F/tb_srclog_$Z.json $REST $F/srclog_$Z.json --max_scenes 0 --procs $P \
    --nboot 1 --arms $ARMS > $O/logs/labels_full_srclog_$Z.log 2>&1
  say "srclog exit $?"
fi
if [ "$($PY -I -c "import json; print(len(json.load(open('$F/tb_label_$Z.json'))))")" != "0" ]; then
  say "labels start"
  A5_SRC=$ACT A5_OUT=$LAB A5_REUSE=$OLD A5_ARMS=$(echo $ARMS | tr ' ' ',') $PY -I a5labels.py $COMMON $F/tb_label_$Z.json \
    $REST $F/labels_$Z.json --max_scenes 0 --procs $P --nboot 1 --arms O-OBJT > $O/logs/labels_full_$Z.log 2>&1
  say "labels exit $?"
fi
say "size $Z done: $(ls $LAB | grep -c pkl.gz) new label files"
