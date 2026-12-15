#!/bin/bash
# matched-rate analysis of the frozen generalisation runs (a5_gen.sh); same contrasts as a5_matched.sh plus tie-safe rules.
# usage: a5_gen_analyse.sh <oof|insample|oof_oracle|tiesafe>  -> a5/gen_matched_<tag>.json
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/a5; F=$O/gen
PY=/home/uservutl/envs/semcom-a/bin/python; TAG=$1
cd $R/swarmbridge/experiments/swarmwm/w0
G=greedy-objt-Rc0.1-Osn7; Q=q3u-Rc0.1; QC=q3uc-Rc0.1; GB=a5-gbdt_SC-Rc0.1; MC=a5-mlp_SC-Rc0.1; MS=a5-mlp_S-Rc0.1; OC=ocl-Rc0.1
M="$GB:$G,$MC:$G,$MS:$G,$GB:$Q,$MC:$Q,$GB:$QC,$MC:$MS,$GB:$MC,$G:$Q,$QC:$Q"
TSM="a5-r_only_ts-Rc0.1:$Q,a5-age_only_ts-Rc0.1:$Q,a5-cov_only_ts-Rc0.1:$Q,a5-analytic_lifetime_ts-Rc0.1:$Q,a5-analytic_lifetime_ts-Rc0.1:$G"
case $TAG in
  oof)        OFFS=3,6,9; LOAD=$W/a5/gen_oof.pkl.gz; ARMS=$(cat $F/arms_full.txt); M="$M,$TSM" ;;
  oof_oracle) OFFS=3,6,9; LOAD=$W/a5/gen_oof.pkl.gz,$W/a5/gen_oof_oracle.pkl.gz; ARMS="$(cat $F/arms_full.txt) ocl-L0-Rc0.1 ocl-L4-Rc0.1"; M="$M,$TSM,$OC:$GB,$OC:$G" ;;
  insample)   OFFS=1,2,4,5,7,8,10,11; LOAD=$W/a5/gen_insample.pkl.gz; ARMS=$(cat $F/arms_core.txt) ;;
  tiesafe)    OFFS=0; LOAD=$W/w0/planning3_p3base.pkl.gz,$W/w0/planning3_p3a2.pkl.gz,$W/a5/closed_round1.pkl.gz,$W/a5/gen_tiesafe.pkl.gz
              ARMS="$(cat $F/arms_tiesafe.txt) $(cat $O/post/arms_round1.txt | tr ' ' '\n' | grep -E 'gbdt_SC|O-OBJT' | tr '\n' ' ') q3u-T0-Rc0.1 q3u-T9.21-Rc0.1 q3u-T25-Rc0.1 q3u-T50-Rc0.1 q3u-T100-Rc0.1 greedy-objt-L0-Rc0.1-Osn7 greedy-objt-L0.00003-Rc0.1-Osn7 greedy-objt-L0.0001-Rc0.1-Osn7 greedy-objt-L0.0003-Rc0.1-Osn7"
              M="$TSM,$GB:$G" ;;
esac
export PLAN_MATCHED="$M" PLAN_RATES=0.05,0.08,0.10,0.12,0.15 PLAN_NBOOT=1000 OMP_NUM_THREADS=1 COV2_SCENE_STRIDE=12 COV2_SCENE_OFFSETS=$OFFS
export PLAN_VALID=$R/runs/swarmwm/planning3/validity.json
$PY -I plan2_analyse.py $W/det_train $R/runs/swarmwm/data_audit/timebase_trainval.json $W/gt/gt_tracks_train.npz \
  /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt $O/gen_matched_$TAG.json --max_scenes 0 \
  --procs 1 --nboot 1000 --load $LOAD --arms $ARMS > $O/logs/gen_matched_$TAG.log 2>&1 && touch $F/matched_$TAG.done
echo "$(date '+%F %T') matched $TAG exit $?" >> $F/status.log
