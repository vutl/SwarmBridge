#!/bin/bash
# learned Q/C phase 1b (after review of e489a01f + closed-loop r0): logs with receiver-footprint features and paired
# send/no-send counterfactual labels; logging policies Q0/Q1/Q3 plus the r0 learned policy Lu (on-policy states), train
# scenes only. Then qc_train2 (no-fp and fp, 3 MLP seeds, PR-AUC/lift, reduced data, held-out delay/policy) and the
# closed-loop val grid.
R=/mnt/c/Users/USER/Documents/SwarmBridge; S=$R/runs/swarmwm/scripts; L=$R/runs/swarmwm/logs; O=$R/runs/swarmwm/w0
W=/home/uservutl/work/swarmwm/w0; PY="/home/uservutl/envs/semcom-a/bin/python -I"; QT=$R/swarmbridge/experiments/swarmwm/w0/qc_train2.py
ISWM_HEADS=$W/qc_heads_r0.npz COV2_SCENE_STRIDE=2 bash $S/iswm_log.sh 0 $W/qc1b_log.json $W/qc1b_log.npz 2 \
  Q0-d1-N4 Q0-rd-N4 Q1-d1-N4-t2 Q1-rd-N4-t2 Q3-d1-N4 Q3-rd-N4 Lu-d1-N4 Lu-rd-N4 > $L/qc1b_log.log 2>&1
echo "exit $?" >> $L/qc1b_log.log
$PY $QT $W/qc1b_log.npz --out_heads $W/qc1b_heads_mlp.npz --out_json $O/qc1b_train_mlp.json --seeds 0 1 2 > $L/qc1b_train_mlp.log 2>&1
echo "exit $?" >> $L/qc1b_train_mlp.log
$PY $QT $W/qc1b_log.npz --out_heads $W/qc1b_heads_mlpfp.npz --out_json $O/qc1b_train_mlpfp.json --fp --seeds 0 1 2 > $L/qc1b_train_mlpfp.log 2>&1
echo "exit $?" >> $L/qc1b_train_mlpfp.log
while ! grep -q "^exit" $L/iswm_qc_val_r1.log 2>/dev/null; do sleep 120; done
export ISWM_GRID=v2 ISWM_NBOOT=300 ISWM_RATES=1.0,1.5,3.0
export ISWM_MATCHED="Lu-mmlpfp:Lu-mmlp,Lu-mmlpfp:Q3,Lcf-mmlp:Q3,Lcf-mmlpfp:Q3,Lcf-mmlpfp:Lu-mmlpfp,Lcf-mmlp:Lu-mmlp,Lqc-mmlpfp:Lqc-mmlp,Lu-mmlp:Q3,Q7x:Lu-mmlpfp,Q7x:Lcf-mmlpfp,Q7x:Q3"
export ISWM_FACTORIAL=""
A=""
for d in d1 rd; do for c in N1 N2 N4 N8 Ninf; do
  A="$A Q3-$d-$c Q7x-$d-$c"
  for m in mmlp mmlpfp; do for q in Lu Lcf Lqc; do A="$A $q-$d-$c-$m"; done; done
done; done
ISWM_HEADS=$W/qc1b_heads_mlp.npz,$W/qc1b_heads_mlpfp.npz bash $S/iswm_run.sh 0 $O/iswm_qc1b_val.json --procs 4 --nboot 300 \
  --dump $W/iswm_qc1b_val.pkl.gz --arms $A > $L/iswm_qc1b_val.log 2>&1
echo "exit $?" >> $L/iswm_qc1b_val.log
