#!/bin/bash
# Send rate of the ETSI-style rule against its threshold on 9 A5 training scenes (offset 1), used only to choose the threshold grid.
# usage: etsi_calib.sh <out tag> <procs> arm...
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; PY=/home/uservutl/envs/semcom-a/bin/python
T=$1; P=$2; shift 2; O=$R/runs/swarmwm/etsi; mkdir -p $O/logs $W/etsi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1 PLAN_VALID=$R/runs/swarmwm/planning3/validity.json
export COV2_SCENE_STRIDE=12 COV2_SCENE_OFFSETS=1
cd $R/swarmbridge/experiments/swarmwm/w0
$PY -I planning3.py $W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 \
  $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt $O/calib_$T.json --max_scenes 9 --procs $P --nboot 2 --dump $W/etsi/calib_$T.pkl.gz --arms "$@" > $O/logs/calib_$T.log 2>&1
echo "exit $?"
$PY -I -c "
import gzip, pickle, sys
d = pickle.load(gzip.open('$W/etsi/calib_$T.pkl.gz', 'rb')); print(len(d), 'scenes')
for a in d[next(iter(d))]:
    b = sum(d[s][a]['bits'] for s in d); t = sum(d[s][a]['rx_time'] for s in d); n = sum(d[s][a]['n_pkts'] for s in d); f = sum(d[s][a]['frames'] for s in d)
    print(f'{a:32s} kbit/s {b/t/1000:.4f} sent {n/f:.3f}')"
