#!/bin/bash
# 23/12 controls smoke (channel-regimes-design.md s8): (1) regression: existing arm strings on design scene 0 must equal
# the chain's existing dumps (recs, bits, n_pkts, ack_bits); (2) the new arms run. 1 proc.
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/chan/ctl
PY=/home/uservutl/envs/semcom-a/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1 COV2_SCENE_STRIDE=12 COV2_SCENE_OFFSETS=0
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json RXB_MODELS=$W/rxb/models CHAN_MODELS=$W/chan/models
cd $R/swarmbridge/experiments/swarmwm/w0
COMMON="$W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt"
mkdir -p $W/chan/ctl_smoke
OLD="a5-rxb_SAB-T0.65763-Rc0.1-CHLb30-Vack a5-rxb_S-T0.45632-Rc0.1-CHLb30 q3u-T9.21-Rc0.1-CHLb30"
NEW="q3u-T9.21-Rc0.1-CHLb30-SL0 q3u-T9.21-Rc0.1-CHLb30-SLG q3uc-T9.21-Rc0.1-CHR0-SLG110 a5-rxb_SG-T0.65634-Rc0.1-CHR0-Vack-POs1 a5-rxb_SAB-T0.65763-Rc0.1-CHLb30-Vack-POw4 a5-rxb_SAB-T0.65763-Rc0.1-CHR0-Vack-POv2 greedy-objt-L0.0001-Rc0.1-Osn7-CHR0-SL0 greedy-objt-L0.0001-Rc0.1-Osn7-CHR0-SLG"
PLAN_OUT=$W/chan/ctl_smoke/actions $PY -I planning3.py $COMMON $O/smoke.json --max_scenes 1 --procs 1 --nboot 5 \
  --dump $W/chan/ctl_smoke/smoke.pkl.gz --arms $OLD $NEW > $O/logs/smoke.log 2>&1
echo "smoke exit $?"
$PY -I - <<'PYEOF'
import gzip, pickle, numpy as np
W = "/home/uservutl/work/swarmwm"
new = pickle.load(gzip.open(f"{W}/chan/ctl_smoke/smoke.pkl.gz", "rb"))
old = {}
for ch in ("SAB", "S", "q3u"):
    for s, d in pickle.load(gzip.open(f"{W}/chan/dumps/closed_Lb30_design_{ch}.pkl.gz", "rb")).items():
        old.setdefault(s, {}).update(d)
s = list(new)[0]
ok = True
for arm in ("a5-rxb_SAB-T0.65763-Rc0.1-CHLb30-Vack", "a5-rxb_S-T0.45632-Rc0.1-CHLb30", "q3u-T9.21-Rc0.1-CHLb30"):
    a, b = new[s][arm], old[s][arm]
    same = np.array_equal(a["recs"], b["recs"], equal_nan=True) and all(a[k] == b[k] for k in ("bits", "n_pkts", "ack_bits", "n_gt"))
    ok &= same
    print("REGRESSION", s, arm, "identical" if same else "DIFFERENT")
for arm, d in new[s].items():
    print(f"{arm:48s} bits {d['bits']:7.0f} pkts {d['n_pkts']:4d} recs {len(d['recs'])} tp {int(d['recs'][:,1].sum())}"
          f" pose_bits {d.get('pose_bits')} coord {d.get('coord')}")
print("REGRESSION", "PASS" if ok else "FAIL")
PYEOF
