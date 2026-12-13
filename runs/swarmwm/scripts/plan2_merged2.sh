#!/bin/bash
# merged matched-rate analysis p2a+p2b+p2c+p2d (future_obs / future_both at lambda 3e-5, 1e-4 -> overlapping rates)
W=/home/uservutl/work/swarmwm/w0
export PLAN_LOAD=$W/planning2_p2a.pkl.gz,$W/planning2_p2b.pkl.gz,$W/planning2_p2c.pkl.gz,$W/planning2_p2d.pkl.gz
export PLAN_ARMS="O-OBJT q3u-T0 q3u-T9.21 q3u-T25 q3u-T50 q3u-T100 q3uc-T9.21 q3uc-T25 q3uc-T50 q3uc-T100 greedy-objt-L0 greedy-objt-L0.00003 greedy-objt-L0.0001 greedy-objt-L0.0003 greedy-objt-L0.001 roll-objt-H3-L0 roll-objt-H3-L0.00003 roll-objt-H3-L0.0001 roll-objt-H3-L0.0003 roll-objt-H3-L0.001 roll-objt-H5-L0 roll-objt-H10-L0 roll-cv-H3-L0 roll-future_obs-H3-L0 roll-future_obs-H3-L0.00003 roll-future_obs-H3-L0.0001 roll-future_both-H3-L0 roll-future_both-H3-L0.00003 roll-future_both-H3-L0.0001 beam-objt-H3-W2-L0 beam-objt-H3-W8-L0"
export PLAN_RATES=0.03,0.05,0.08,0.10,0.12,0.15 PLAN_NBOOT=1000
PLAN_MATCHED_OVR="roll-objt-H3:greedy-objt,roll-objt-H3:q3u,greedy-objt:q3u,roll-objt-H3:q3uc,q3uc:q3u,roll-future_obs-H3:roll-objt-H3,roll-future_both-H3:roll-objt-H3,roll-future_both-H3:roll-future_obs-H3,beam-objt-H3-W2:roll-objt-H3,beam-objt-H3-W8:roll-objt-H3" bash /mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/scripts/plan2_analyse.sh p2merged2 12 12
