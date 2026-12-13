#!/bin/bash
# planner v3 continuation from A4 (after the WSL CPU increase); same steps as plan3_master.sh 3b-8
# planner v3: everything remaining, unattended (train split; 12 evaluation scenes = stride 12 offset 0; val/test untouched)
# 1 PAIR/PAIR3 under the tuned receiver Rc0.1 -> pre-declared objective choice (plan3_choose.py)
# 2 baselines (p3base)  3 ablation A1.5/A2/A3 (p3a2), A4 (p3a4)  4 metadata variant (p3meta)
# 5 PAIR q3u under Rc0.1  6 matched-rate analyses (p2 incl. p2d; p3)  7 latency (1 proc)  8 ex regret
R=/mnt/c/Users/USER/Documents/SwarmBridge; S=$R/runs/swarmwm/scripts; L=$R/runs/swarmwm/logs; O=$R/runs/swarmwm/planning3
W=/home/uservutl/work/swarmwm; PY="/home/uservutl/envs/semcom-a/bin/python -I"; P=8
LG=$L/plan3_master.log
say() { echo "$(date '+%m-%d %H:%M') $*" >> $LG; }
say "continue from A4 (P=$P)"
OBJ=$(cat $O/chosen_obj.txt)
if [ "$OBJ" = "v2" ]; then OT=t0.7; else OT=${OBJ}_t0.7; fi
LAMS="0 0.00003 0.0001 0.0003"
A=""; for LAM in $LAMS; do A="$A roll-objt-H3-L$LAM-Rc0.1-O$OT-Blam"; done
bash $S/planning3.sh p3a4 12 12 $P $A > $L/plan3_a4.log 2>&1; say "p3a4 $?"
# 4 metadata variant (3-bit existence r per packet, charged)
A=""; for T in 0 9.21 25 50 100; do A="$A q3u-T$T-Rc0.1_m"; done
for LAM in $LAMS; do A="$A greedy-objt-L$LAM-Rc0.1_m-O$OBJ"; done
bash $S/planning3.sh p3meta 12 12 $P $A > $L/plan3_meta.log 2>&1; say "p3meta $?"
# 5 PAIR q3u under Rc0.1
export LIFE_RX=c0.1
bash $S/lifetime.sh PAIR evalrc 12 12 0 $P q3u-T9.21 > $L/life_pairrc_q3u.log 2>&1; say "PAIR rc q3u $?"
bash $S/lifetime.sh PAIR3 evalrc 12 12 0 $P q3u-T9.21 > $L/life_pair3rc_q3u.log 2>&1; say "PAIR3 rc q3u $?"
bash $S/life_pair_analyse.sh evalrc q3u-T9.21 $O/pair_rc_q3u-T9.21.json > $L/life_pairrc_analyse_q3u.log 2>&1
unset LIFE_RX
# 6 analyses
bash $S/plan2_merged2.sh > $L/plan2_merged2.log 2>&1; say "p2merged2 $?"
OBJ=$OBJ OT=$OT bash $S/plan3_analyse.sh > $L/plan3_analyse.log 2>&1; say "p3 analyse $?"
# 7 latency: one process, 2 scenes
bash $S/planning3.sh p3lat 2 12 1 q3u-T9.21-Rc0.1 greedy-objt-L0-Rc0.1-O$OBJ greedy-objt-H3-L0-Rc0.1-O$OT \
  roll-objt-H3-L0-Rc0.1-O$OT-Blam > $L/plan3_lat.log 2>&1; say "p3lat $? load: $(cat /proc/loadavg)"
# 8 exhaustive-search regret of greedy / roll (3 scenes)
PLAN_COMPARE=1 bash $S/planning3.sh p3ex 3 12 3 ex-objt-H3-L0-Rc0.1-O$OT-Blam > $L/plan3_ex.log 2>&1; say "p3ex $?"
say "exit 0"
