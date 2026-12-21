#!/bin/bash
# PRef pref6 active sensing (draft prereg reports/phases/2026-12-15_cisdm/pref6-prereg.md). NOT LAUNCHED.
# Resumable: every stage appends one jsonl line per (point, arm, block) and is re-run with --resume; finished stages are
# skipped via flags in $D/flags. Usage: bash pref6_plan.sh [procs=6] [last_stage=variants] [lean (any 3rd arg)]
# Order: tests (fail-fast) -> mini (exact DP, 1 proc) -> pilot (25M seeds) -> tune -> main (24M) -> variants (24M)
#        -> analyses. Estimated wall time at 6 procs: see prereg section 9.
R=/mnt/c/Users/USER/Documents/SwarmBridge; D=$R/runs/swarmwm/a1/pref6; PY=/home/uservutl/envs/semcom-a/bin/python
P=${1:-6}; LAST=${2:-variants}; LEAN=${3:+--lean}; ST=$D/status.log
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p $D/logs $D/flags
cd $R/swarmbridge/experiments/swarmwm/a1
log() { echo "$(date '+%F %T') $*" >> $ST; }
stage() {  # name, command...
  local n=$1; shift
  if [ -f $D/flags/$n.done ]; then log "$n already done"; return 0; fi
  log "$n start"
  "$@" >> $D/logs/$n.log 2>&1
  local rc=$?
  log "$n exit $rc"
  if [ $rc -ne 0 ]; then log "STOP at $n"; exit $rc; fi
  touch $D/flags/$n.done
}
stage tests $PY -I -m pytest -q -p no:cacheprovider test_pref5.py test_pref6.py
stage pilot $PY -I pref6_plan.py --stage pilot --procs $P --resume
stage tune $PY -I pref6_plan.py --stage tune
[ "$LAST" = "tune" ] && { log "stop after tune (requested)"; exit 0; }
stage main $PY -I pref6_plan.py --stage main --procs $P --resume $LEAN
stage analyse_main $PY -I pref6_plan.py --stage analyse --of main
[ "$LAST" = "main" ] && { log "stop after main (requested)"; exit 0; }
stage variants $PY -I pref6_plan.py --stage variants --procs $P --resume $LEAN
stage analyse_variants $PY -I pref6_plan.py --stage analyse --of variants
stage mini env PREF6_MINI_K=2 $PY -I pref6_plan.py --stage mini --procs 1   # moved after variants (21/12 19:50): one K=2 cell reached 8.9 GB RSS; mini is a stand-alone exact-DP check
stage mini_k3 env PREF6_MINI_K=3 $PY -I pref6_plan.py --stage mini --procs 1   # deferred exact-DP K=3 cells, 1 proc (3-3.6 GB each)
log "PREF6 DONE"
