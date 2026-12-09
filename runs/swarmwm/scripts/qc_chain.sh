#!/bin/bash
# learned Q/C phase 1 chain (detached): train r0 heads on logging-policy data -> closed-loop val grid (oracles + learned,
# matched-rate contrasts + knowledge x reliability factorial) -> DAgger round (log learned policies on train) -> r1 heads
# -> val learned arms with r1 heads.
R=/mnt/c/Users/USER/Documents/SwarmBridge; S=$R/runs/swarmwm/scripts; L=$R/runs/swarmwm/logs; O=$R/runs/swarmwm/w0
W=/home/uservutl/work/swarmwm/w0; PY="/home/uservutl/envs/semcom-a/bin/python -I"; QT=$R/swarmbridge/experiments/swarmwm/w0/qc_train.py
while ! grep -q "^exit" $L/qc_log_train.log 2>/dev/null; do sleep 60; done
$PY $QT $W/qc_log_train.npz --out_heads $W/qc_heads_r0.npz --out_json $O/qc_train_r0.json > $L/qc_train_r0.log 2>&1
echo "exit $?" >> $L/qc_train_r0.log
while ! grep -q "^exit" $L/coverage2_s1.log 2>/dev/null; do sleep 60; done
export ISWM_GRID=v2 ISWM_NBOOT=300 ISWM_RATES=1.0,1.5,3.0
export ISWM_MATCHED="Lqc:L3c,Lq:Q3,Lqc:Q3,Lqc:Lq,Lu:Lqc,Lu:Q3,L3c:Q3,Lc0:Q0,Q7x:Q3,Q7x:Lq,Q7xg:Lqc,Q7xg:L3c,Q0g:Q0"
export ISWM_FACTORIAL="Q0,Q0g,Q7x,Q7xg;Q0,Lc0,Lq,Lqc"
A=""
for d in d1 rd; do for c in N1 N2 N4 N8 Ninf; do
  for q in Q0 Q0g Q3 Q7x Q7xg Lq Lqc Lu Lc0 L3c; do A="$A $q-$d-$c"; done
  A="$A Lq-$d-$c-mlr Lqc-$d-$c-mlr"
done; done
ISWM_HEADS=$W/qc_heads_r0.npz bash $S/iswm_run.sh 0 $O/iswm_qc_val_r0.json --procs 4 --nboot 300 \
  --dump $W/iswm_qc_val_r0.pkl.gz --arms $A > $L/iswm_qc_val_r0.log 2>&1
echo "exit $?" >> $L/iswm_qc_val_r0.log
# DAgger round 1: states visited by the learned policies
ISWM_HEADS=$W/qc_heads_r0.npz COV2_SCENE_STRIDE=2 bash $S/iswm_log.sh 0 $W/qc_log_dag1.json $W/qc_log_dag1.npz 4 \
  Lqc-d1-N4 Lqc-rd-N4 Lu-d1-N4 Lu-rd-N4 > $L/qc_log_dag1.log 2>&1
echo "exit $?" >> $L/qc_log_dag1.log
$PY $QT $W/qc_log_train.npz $W/qc_log_dag1.npz --out_heads $W/qc_heads_r1.npz --out_json $O/qc_train_r1.json \
  > $L/qc_train_r1.log 2>&1
echo "exit $?" >> $L/qc_train_r1.log
A=""
for d in d1 rd; do for c in N1 N2 N4 N8 Ninf; do for q in Q3 Q7x Lq Lqc Lu L3c; do A="$A $q-$d-$c"; done; done; done
ISWM_MATCHED="Lqc:L3c,Lq:Q3,Lqc:Q3,Lu:Lqc,Q7x:Lq" ISWM_FACTORIAL="" ISWM_HEADS=$W/qc_heads_r1.npz \
  bash $S/iswm_run.sh 0 $O/iswm_qc_val_r1.json --procs 4 --nboot 300 --dump $W/iswm_qc_val_r1.pkl.gz --arms $A \
  > $L/iswm_qc_val_r1.log 2>&1
echo "exit $?" >> $L/iswm_qc_val_r1.log
