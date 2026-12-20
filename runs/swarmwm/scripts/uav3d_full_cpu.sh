#!/bin/bash
# CPU side of the 20-row UAV3D pipeline (21/12). Same scripts and settings as the 140/30-scene caches, new namespaces:
#   manifest   runs/swarmwm/uav3d_v1_manifest_full.json          (uav3d_manifest_full.py; old manifest unchanged)
#   GT tracks  ~/work/swarmwm/gt_full/gt_tracks_{train,val}.npz   (uav3d_gt_dynamics.py extract, as gt_dynamics.sh)
#   timebase   runs/swarmwm/data_audit/timebase_trainval_full.json (uav3d_timebase.py, as timebase.sh)
#   W0 tracks  ~/work/swarmwm/w0/tracks_{train,val}_full_m0.npz   (w0/tracks.py, as w0_tracks.sh; after the GPU job)
#   audit      runs/swarmwm/data_audit/uav3d_coverage_full.json   (uav3d_audit.py in full-pool mode)
# Test scenes: listed in the manifest only, never extracted or processed. Resumable via flags.
set -u
R=/mnt/c/Users/USER/Documents/SwarmBridge; PY=/home/uservutl/envs/semcom-a/bin/python; V1=/home/uservutl/data/uav3d/v1.0
W=/home/uservutl/work/swarmwm; A=$R/runs/swarmwm/data_audit; L=$R/runs/swarmwm/logs/uav3d_full_cpu.log; FL=$W/full_flags
S=$R/swarmbridge/experiments/swarmwm
mkdir -p $FL $W/gt_full $W/w0
log() { echo "$(date '+%F %T') $*" >> $L; }
step() { local n=$1; shift; [ -f $FL/$n.done ] && { log "$n already done"; return 0; }
  log "$n start"; "$@" >> $L 2>&1; local rc=$?; log "$n exit $rc"; [ $rc -eq 0 ] || { log "STOP at $n"; exit $rc; }; touch $FL/$n.done; }
while [ ! -f $V1/sweeps/town03_row5.done ]; do sleep 60; done
step manifest $PY -I $S/data/uav3d_manifest_full.py $V1 $R/runs/swarmwm/uav3d_v1_manifest.json $R/runs/swarmwm/uav3d_v1_manifest_full.json
step gt $PY -I $S/data/uav3d_gt_dynamics.py $V1 $R/runs/swarmwm/uav3d_v1_manifest_full.json $W/gt_full $A/gt_dynamics_full.json
step timebase $PY -I $S/data/uav3d_timebase.py $W/gt_full $A/timebase_trainval_full.json $A/predictability_seconds_full.json
log "waiting for the GPU job (FULL_ALL_DONE)"
while ! grep -q FULL_ALL_DONE $R/runs/swarmwm/logs/gpu_infer_full.log 2>/dev/null; do sleep 300; done
for sp in train val; do
  step tracks_$sp $PY -I $S/w0/tracks.py $W/det_${sp}_full $sp $A/timebase_trainval_full.json $W/gt_full/gt_tracks_$sp.npz \
    $V1 $W/w0/tracks_${sp}_full_m0.npz --max_scenes 0
done
step audit env AUDIT_MANIFEST=$R/runs/swarmwm/uav3d_v1_manifest_full.json AUDIT_TIMEBASE=$A/timebase_trainval_full.json \
  AUDIT_GT=$W/gt_full AUDIT_DET_ROOTS=det_train_full,det_val_full $PY -I $S/uav3d_audit.py $A/uav3d_coverage_full.json
step shift $PY -I $S/data/uav3d_shift.py $A/uav3d_coverage_full.json $A/uav3d_shift_full.json
log "FULL CPU DONE"
