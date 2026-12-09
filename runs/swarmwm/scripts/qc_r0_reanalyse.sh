#!/bin/bash
# re-analysis of closed-loop r0 from the dump after the family() fix (LR and MLP variants were pooled in matched-rate curves)
R=/mnt/c/Users/USER/Documents/SwarmBridge; S=$R/runs/swarmwm/scripts; L=$R/runs/swarmwm/logs; O=$R/runs/swarmwm/w0; W=/home/uservutl/work/swarmwm/w0
export ISWM_GRID=v2 ISWM_NBOOT=300 ISWM_RATES=1.0,1.5,3.0
export ISWM_MATCHED="Lqc:L3c,Lq:Q3,Lqc:Q3,Lqc:Lq,Lu:Lqc,Lu:Q3,Lu:L3c,L3c:Q3,Lc0:Q0,Q7x:Q3,Q7x:Lq,Q7x:Lu,Q7xg:Lqc,Q7xg:L3c,Q7xg:Lu,Q0g:Q0,Lqc-mlr:L3c,Lq-mlr:Q3,Lqc-mlr:Q3,Lqc:Lqc-mlr,Lq:Lq-mlr"
export ISWM_FACTORIAL="Q0,Q0g,Q7x,Q7xg;Q0,Lc0,Lq,Lqc;Q0,Lc0,Lq-mlr,Lqc-mlr"
A=""
for d in d1 rd; do for c in N1 N2 N4 N8 Ninf; do
  for q in Q0 Q0g Q3 Q7x Q7xg Lq Lqc Lu Lc0 L3c; do A="$A $q-$d-$c"; done
  A="$A Lq-$d-$c-mlr Lqc-$d-$c-mlr"
done; done
ISWM_HEADS=$W/qc_heads_r0.npz bash $S/iswm_run.sh 0 $O/iswm_qc_val_r0fix.json --procs 1 --nboot 300 \
  --load $W/iswm_qc_val_r0.pkl.gz --arms $A > $L/iswm_qc_val_r0fix.log 2>&1
echo "exit $?" >> $L/iswm_qc_val_r0fix.log
