#!/bin/bash
# Smoke for chan_labels.py (channel-regimes-design.md s8.4): first label scene, one regime and source, 1 process.
# usage: chl_smoke.sh [regime=Lb30] [src=q3u]
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/chan/ctl
PY=/home/uservutl/envs/semcom-a/bin/python; RG=${1:-Lb30}; SRC=${2:-q3u}; OUT=$W/chan/labels_smoke
mkdir -p $O/logs $O/runs $OUT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json RXB_MODELS=$W/rxb/models CHAN_MODELS=$W/chan/models A5_RX=c0.1
cd $R/swarmbridge/experiments/swarmwm/w0
t0=$(date +%s)
CHL_REGS=$RG CHL_SRC=$SRC CHL_OUT=$OUT $PY -I chan_labels.py $W/det_train_full $O/tb_chl_smoke.json \
  $W/gt_full/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_full_m0.npz $W/w0/run1/objt_s0.pt \
  $O/runs/chl_smoke.json --max_scenes 0 --procs 1 --nboot 1 --arms O-OBJT > $O/logs/chl_smoke.log 2>&1
echo "exit $? wall $(( $(date +%s) - t0 )) s" >> $O/logs/chl_smoke.log
$PY -I - $OUT >> $O/logs/chl_smoke.log 2>&1 <<'PYEOF'
import glob, gzip, pickle, sys
import numpy as np
for p in sorted(glob.glob(sys.argv[1] + "/chl_*.pkl.gz")):
    d = pickle.load(gzip.open(p, "rb"))
    L, M = d["L"], d["meta"]
    print(p.split("/")[-1], "rows", len(L), "X", d["X"].shape, "F", d["F"].shape, "C", d["C"].shape,
          "nan X", float(np.isnan(d["X"]).mean()), "nan F", float(np.isnan(d["F"]).mean()))
    print(" dU mean %.4f sd %.4f frac>0 %.3f frac<0 %.3f | exec %.4f short %.4f rand %.4f | bits %.0f" % (
        L[:, 2].mean(), L[:, 2].std(), (L[:, 2] > 0).mean(), (L[:, 2] < 0).mean(), L[M[:, 4] == 1, 2].mean(),
        L[M[:, 5] == 1, 2].mean(), L[M[:, 6] == 1, 2].mean(), M[:, 3].mean()))
    print(" decisions", len(np.unique(M[:, 0] * 1000 + M[:, 1])), "per r", np.bincount(M[:, 0], minlength=5).tolist())
PYEOF
echo "CHL SMOKE DONE" >> $O/logs/chl_smoke.log
