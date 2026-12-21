#!/bin/bash
# Channel-regime smoke (channel-regimes-design.md s7): 1 design scene; legacy arms vs their -CHR0 copies (both views) must
# give identical actions and evaluation records; one lossy regime with C-hat logging must run. usage: chan_smoke.sh
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$W/chan/smoke
PY=/home/uservutl/envs/semcom-a/bin/python
mkdir -p $O
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1 COV2_SCENE_STRIDE=12 COV2_SCENE_OFFSETS=0
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json RXB_MODELS=$W/rxb/models
cd $R/swarmbridge/experiments/swarmwm/w0
COMMON="$W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt"
L="q3u-T9.21-Rc0.1 greedy-objt-L0-Rc0.1-Osn7 a5-rxb_S-T0.45632-Rc0.1 a5-rxb_SAB-T0.30006-Rc0.1 a5-rxb_SLB-T0.29965-Rc0.1 a5-rxb_SC-T0.23031-Rc0.1"
A=""; for a in $L; do A="$A $a $a-CHR0 $a-CHR0-Vack"; done
PLAN_OUT=$O/eq $PY -I planning3.py $COMMON $O/eq.json --max_scenes 1 --procs 1 --nboot 5 --dump $O/eq.pkl.gz --arms $A \
  > $O/eq.log 2>&1; echo "eq exit $?"
$PY -I - $O/eq.pkl.gz $L <<'PYEOF'
import gzip, pickle, sys
import numpy as np
per = pickle.load(gzip.open(sys.argv[1], "rb"))
bad = 0
for s, d in per.items():
    for a in sys.argv[2:]:
        for b in (a + "-CHR0", a + "-CHR0-Vack"):
            x, y = d[a], d[b]
            same = np.array_equal(x["recs"], y["recs"], equal_nan=True) and x["bits"] == y["bits"] and x["n_gt"] == y["n_gt"]
            print(s, b, "IDENTICAL" if same else "DIFFERENT", x["bits"], y["bits"], "ack_bits", y.get("ack_bits"))
            bad += not same
print("EQUALITY", "PASS" if bad == 0 else f"FAIL ({bad})")
PYEOF
B="q3u-T9.21-Rc0.1-CHLb30A q3u-T9.21-Rc0.1-CHLb30A-Vack a5-rxb_SAB-T0.30006-Rc0.1-CHLb30A-Vack a5-rxb_SABp-T0.30006-Rc0.1-CHLb30A-Vack a5-rxb_SC-T0.23031-Rc0.1-CHLb30A-Vack greedy-objt-L0-Rc0.1-Osn7-CHD4"
CHAN_LOG=$O/log PLAN_OUT=$O/lossy $PY -I planning3.py $COMMON $O/lossy.json --max_scenes 1 --procs 1 --nboot 5 \
  --dump $O/lossy.pkl.gz --arms $B > $O/lossy.log 2>&1; echo "lossy exit $?"
grep -h '"n_sent"\|"n_delivered"\|"n_acked"\|"ack_bits"' $O/lossy/*.json | tr -s ' ' | paste - - - - | head -10
ls -la $O/log | head
