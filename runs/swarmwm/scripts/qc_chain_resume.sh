#!/bin/bash
# resume of qc_chain.sh after the console windows were closed (09/12 ~20:20): r0 heads + val r0 are done; redo the
# DAgger-inspired aggregation logging, r1 training and val r1.
R=/mnt/c/Users/USER/Documents/SwarmBridge; S=$R/runs/swarmwm/scripts; L=$R/runs/swarmwm/logs; O=$R/runs/swarmwm/w0
W=/home/uservutl/work/swarmwm/w0; PY="/home/uservutl/envs/semcom-a/bin/python -I"; QT=$R/swarmbridge/experiments/swarmwm/w0/qc_train.py
ISWM_HEADS=$W/qc_heads_r0.npz COV2_SCENE_STRIDE=2 bash $S/iswm_log.sh 0 $W/qc_log_dag1.json $W/qc_log_dag1.npz 3 \
  Lqc-d1-N4 Lqc-rd-N4 Lu-d1-N4 Lu-rd-N4 > $L/qc_log_dag1.log 2>&1
echo "exit $?" >> $L/qc_log_dag1.log
$PY $QT $W/qc_log_train.npz $W/qc_log_dag1.npz --out_heads $W/qc_heads_r1.npz --out_json $O/qc_train_r1.json \
  > $L/qc_train_r1.log 2>&1
echo "exit $?" >> $L/qc_train_r1.log
export ISWM_GRID=v2 ISWM_NBOOT=300 ISWM_RATES=1.0,1.5,3.0
A=""
for d in d1 rd; do for c in N1 N2 N4 N8 Ninf; do for q in Q3 Q7x Lq Lqc Lu L3c; do A="$A $q-$d-$c"; done; done; done
ISWM_MATCHED="Lqc:L3c,Lq:Q3,Lqc:Q3,Lu:Lqc,Lu:Q3,Q7x:Lq,Q7x:Lu" ISWM_FACTORIAL="" ISWM_HEADS=$W/qc_heads_r1.npz \
  bash $S/iswm_run.sh 0 $O/iswm_qc_val_r1.json --procs 3 --nboot 300 --dump $W/iswm_qc_val_r1.pkl.gz --arms $A \
  > $L/iswm_qc_val_r1.log 2>&1
echo "exit $?" >> $L/iswm_qc_val_r1.log
