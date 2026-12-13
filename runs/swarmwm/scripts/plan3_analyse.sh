#!/bin/bash
# matched-rate analysis of the planner v3 ablation (needs env OBJ, OT); A0 = v2 greedy / q3u from the p2 dumps.
# writes runs/swarmwm/planning3/p3_matched.json
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/planning3
LAMS="0 0.00003 0.0001 0.0003"
A="O-OBJT q3u-T0 q3u-T9.21 q3u-T25 q3u-T50 q3u-T100 q3uc-T9.21 q3uc-T25 q3uc-T50 q3uc-T100"
for LAM in $LAMS; do A="$A greedy-objt-L$LAM"; done
for RX in Rc0.1 Ru0.2; do
  A="$A O-OBJT-$RX"; for T in 0 9.21 25 50 100; do A="$A q3u-T$T-$RX"; done
  for T in 9.21 25 50 100; do A="$A q3uc-T$T-$RX"; done
done
for T in 0 9.21 25 50 100; do A="$A q3u-T$T-Rc0.1_m"; done
for LAM in $LAMS; do
  A="$A greedy-objt-L$LAM-Ru0.2 greedy-objt-L$LAM-Rc0.1-O$OBJ greedy-objt-H3-L$LAM-Rc0.1-O$OT roll-objt-H3-L$LAM-Rc0.1-O$OT-Blam greedy-objt-L$LAM-Rc0.1_m-O$OBJ"
  [ "$OBJ" != "v2" ] && A="$A greedy-objt-L$LAM-Rc0.1"
done
G1=greedy-objt-Ru0.2; G15=greedy-objt-Rc0.1; G2=greedy-objt-Rc0.1-O$OBJ; G3=greedy-objt-H3-Rc0.1-O$OT; G4=roll-objt-H3-Rc0.1-O$OT-Blam
M="$G1:greedy-objt,$G2:greedy-objt,$G2:q3u-Rc0.1,$G2:q3uc-Rc0.1,$G3:$G2,$G4:$G3,$G4:$G2,$G4:q3u-Rc0.1,$G4:q3uc-Rc0.1,$G1:q3u-Ru0.2"
M="$M,q3u-Rc0.1:q3u,q3uc-Rc0.1:q3u-Rc0.1,greedy-objt-Rc0.1_m-O$OBJ:$G2,q3u-Rc0.1_m:q3u-Rc0.1"
[ "$OBJ" != "v2" ] && M="$M,$G15:greedy-objt,$G2:$G15"
PLAN_LOAD=""
for T in planning2_p2a planning2_p2b planning2_p2c planning3_p3base planning3_p3a2 planning3_p3a4 planning3_p3meta; do
  [ -s $W/w0/$T.pkl.gz ] && PLAN_LOAD="$PLAN_LOAD,$W/w0/$T.pkl.gz"
done
export PLAN_LOAD=${PLAN_LOAD#,}
export PLAN_RATES=0.03,0.05,0.08,0.10,0.12,0.15 PLAN_NBOOT=1000 OMP_NUM_THREADS=1 COV2_SCENE_STRIDE=12 PLAN_MATCHED="$M"
/home/uservutl/envs/semcom-a/bin/python -I $R/swarmbridge/experiments/swarmwm/w0/plan2_analyse.py $W/det_train \
  $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz /home/uservutl/data/uav3d/v1.0 \
  $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt $O/p3_matched.json --max_scenes 12 --procs 1 --nboot 1000 \
  --load $PLAN_LOAD --arms $A
