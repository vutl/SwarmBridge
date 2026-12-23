#!/bin/bash
# A5 scaling retrain (reports/phases/2026-12-15_cisdm/label-scaling.md s8). Training scenes only (val/test not read).
# Stages (flags in runs/swarmwm/a5/scale/flags, status runs/swarmwm/a5/scale/status.log; resumable):
#   evalsets -> cache (labels of 2,744 PAIR5 files) -> fit (23 splits x 4 models; exit 3 if incomplete)
#   -> offline (8a scaling curve on E, 8b LORO/LOTO vs random CV) -> closed loop on C (8 splits; baselines reused from
#   the frozen new-row run, same timebase/seeds) -> closed report C -> C+ (32 E scenes, baselines run fresh)
#   -> closed report C+.
# Before every heavy step it waits for MemAvailable >= 3 GB. usage: a5_scale.sh [procs=3]
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/a5/scale; SCW=$W/a5/scale
PY=/home/uservutl/envs/semcom-a/bin/python; P=${1:-3}; F=$O/flags; ST=$O/status.log
mkdir -p $F $O/logs $SCW
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json
cd $R/swarmbridge/experiments/swarmwm/w0
say() { echo "$(date '+%F %T') $*" >> $ST; }
memwait() {
  local n=0
  while [ "$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)" -lt 3000 ]; do
    [ $((n % 6)) -eq 0 ] && say "waiting for memory before $1"; n=$((n + 1)); sleep 300; done
}
stage() {  # name, command...
  local n=$1; shift
  if [ -f $F/$n.done ]; then return 0; fi
  memwait $n; say "$n start"
  "$@" >> $O/logs/$n.log 2>&1
  local rc=$?
  say "$n exit $rc"
  if [ $rc -ne 0 ]; then say "STOP at $n"; exit $rc; fi
  touch $F/$n.done
}
SPLITS="s140 s300 s500 e686_f0 e686_f1 e686_f2 e686_f3 e686_f4"
TB_C=$R/runs/swarmwm/data_audit/timebase_newrows_sel.json
TB_P=$R/runs/swarmwm/data_audit/timebase_scale_cplus.json
common() { echo "$W/det_train_full $1 $W/gt_full/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_full_m0.npz $W/w0/run1/objt_s0.pt"; }
arms_of() {  # split -> a5 arms (3 rules x 5 rate-matched thresholds)
  $PY -I -c "
import json; t=json.load(open('$SCW/models/$1/thresholds.json'))
print(' '.join(f'a5-{k}-T'+('%.5g'%v).replace('-','n')+'-Rc0.1' for k in ('gbdt_S','gbdt_SC','mlp_SC') for v in t[k]))"
}
keep_of() {  # set (C|Cplus), split -> comma list of scenes this split's models are evaluated on
  $PY -I -c "
import json; e=json.load(open('$O/evalsets.json')); s='$2'
ks=[x for x in e['$1'] if not s.startswith('e686_f') or e['efold'][x]==int(s[-1])]
print(','.join(ks))"
}
check_dump() {  # dump, keep csv, arms...
  $PY -I - "$@" <<'PYEOF'
import gzip, pickle, sys
d = pickle.load(gzip.open(sys.argv[1], "rb")); keep = sys.argv[2].split(","); arms = sys.argv[3:]
assert len(d) == len(keep), (len(d), len(keep))
for si, r in d.items():
    miss = [a for a in arms if a not in r]
    assert not miss, (si, miss[:3])
print("complete", len(d), "scenes x", len(arms), "arms")
PYEOF
}
closed() {  # set tag, timebase, split (or 'base' for the C+ baselines)
  local set=$1 tb=$2 sp=$3 n=closed_$1_$3 arms keep md
  [ -f $F/$n.done ] && return 0
  if [ "$sp" = base ]; then
    arms="O-OBJT-Rc0.1 q3u-T0-Rc0.1 q3u-T9.21-Rc0.1 q3u-T25-Rc0.1 q3u-T50-Rc0.1 q3u-T100-Rc0.1 greedy-objt-L0-Rc0.1-Osn7 greedy-objt-L0.00003-Rc0.1-Osn7 greedy-objt-L0.0001-Rc0.1-Osn7 greedy-objt-L0.0003-Rc0.1-Osn7 $(tr ' ' '\n' < $R/runs/swarmwm/a5/post/arms_round2.txt | grep -E '^a5-gbdt_SC-' | tr '\n' ' ')"
    keep=$($PY -I -c "import json; print(','.join(json.load(open('$O/evalsets.json'))['$set']))"); md=$W/a5/models_round2
  else
    arms=$(arms_of $sp); keep=$(keep_of $set $sp); md=$SCW/models/$sp
  fi
  [ -z "$keep" ] && { say "$n: no scenes"; touch $F/$n.done; return 0; }
  memwait $n; say "$n start ($(echo $arms | wc -w) arms, $(echo $keep | tr ',' '\n' | wc -l) scenes)"
  A5_MODELS=$md COV2_SCENE_KEEP=$keep PLAN_OUT=$O/actions_${set}_$sp $PY -I planning3.py $(common $tb) $O/$n.json \
    --max_scenes 0 --procs $P --nboot 1 --dump $SCW/$n.pkl.gz --arms $arms > $O/logs/$n.log 2>&1
  local rc=$?
  say "$n exit $rc"
  [ $rc -ne 0 ] && { say "STOP at $n"; exit $rc; }
  check_dump $SCW/$n.pkl.gz $keep $arms >> $O/logs/$n.log 2>&1 || { say "STOP: $n incomplete"; exit 3; }
  touch $F/$n.done
}
rename_json() {  # set -> json {dump: {prefix, thr}}
  $PY -I -c "
import json
out={}
for s in '$SPLITS'.split():
    pre='s686' if s.startswith('e686') else s
    out['$SCW/closed_$1_'+s+'.pkl.gz']=dict(prefix=pre, thr=json.load(open('$SCW/models/'+s+'/thresholds.json')))
json.dump(out, open('$O/rename_$1.json','w'), indent=1)"
}
dumps_of() {  # set, baseline dumps -> comma list incl. the split dumps that exist (folds without C scenes have none)
  local d=$2
  for s in $SPLITS; do [ -f $SCW/closed_$1_$s.pkl.gz ] && d=$d,$SCW/closed_$1_$s.pkl.gz; done
  echo $d
}

say "a5_scale start (procs $P)"
stage evalsets $PY -I a5scale.py evalsets
stage cache $PY -I a5scale.py cache --procs $P
stage fit $PY -I a5scale.py fit --procs $P
stage offline $PY -I a5scale.py offline --nboot 1000
for sp in $SPLITS; do closed C $TB_C $sp; done
rename_json C
stage report_C $PY -I a5scale.py closed --out $O/closed_report_C.json --tb $TB_C --keep $O/keep_C.json --rename $O/rename_C.json \
  --dumps $(dumps_of C $W/a5/gen_newrows_r1.pkl.gz,$W/a5/gen_newrows_r2.pkl.gz)
closed Cplus $TB_P base
for sp in $SPLITS; do closed Cplus $TB_P $sp; done
rename_json Cplus
stage report_Cplus $PY -I a5scale.py closed --out $O/closed_report_Cplus.json --tb $TB_P --keep $O/keep_Cplus.json \
  --rename $O/rename_Cplus.json --dumps $(dumps_of Cplus $SCW/closed_Cplus_base.pkl.gz)
say "A5 SCALE DONE"
