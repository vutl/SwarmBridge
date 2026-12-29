#!/bin/bash
# The statistics of the validation lock on development scenes (rehearsal of lock_stats.py; validation-lock.md s3): choice of the comparator without
# private receiver data, the three tests, TOST, 10,000 replicates with the rate interpolated again in each. No simulation, no validation data.
# usage: lock_dev.sh [tag=oof|design] [procs=3]    -> runs/swarmwm/prm/lock/lock_dev_<tag>.json      (ETSI rule included when its dump exists)
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; PY=/home/uservutl/envs/semcom-a/bin/python; tag=${1:-oof}; P=${2:-3}
O=$R/runs/swarmwm/prm/lock; WA=$W/prm/objective; CD=$W/chan/ctl/dumps; mkdir -p $O/logs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $R/swarmbridge/experiments/swarmwm/w0
V=-Rc0.1-CHR0-Vack
[ $tag = design ] && D="$W/w0/planning3_p3base.pkl.gz,$W/w0/planning3_p3a2.pkl.gz,$W/rxb/closed_design.pkl.gz,$W/a5/gen_tiesafe.pkl.gz" || D="$W/a5/gen_oof.pkl.gz,$W/rxb/closed_oof.pkl.gz"
FAM="greedy=greedy-objt-Rc0.1-Osn7,q3u=q3u-Rc0.1,ABPRMg=a5-prm_ABPRMg$V,S=a5-rxb_S-Rc0.1"; D="$D,$W/prm/v2/dumps/closed_R0_${tag}_ABPRMg.pkl.gz"
for x in ap:ABPRMg:Ap ap:AB2:Ap bt:ABPRMg:Bt; do IFS=: read s r u <<< "$x"; D="$D,$WA/dumps/closed_R0_${tag}_${s}_$r.pkl.gz"; FAM="$FAM,$r$u=a5-prm_$r$u$V"; done
C="q3uSLG110,q3ucSLG110,q3uSLG,q3ucSLG,q3uSL0,q3ucSL0,greedySL0,greedySLG,exist,age,cov,life"
for x in q3u:SLG110 q3uc:SLG110 q3u:SLG q3uc:SLG q3u:SL0 q3uc:SL0; do u=${x%%:*} v=${x##*:}; D="$D,$CD/ctl_R0_${tag}_$u$v.pkl.gz"; FAM="$FAM,$u$v=$u-Rc0.1-CHR0-$v"; done
for v in SL0 SLG; do D="$D,$CD/ctl_R0_${tag}_greedy$v.pkl.gz"; FAM="$FAM,greedy$v=greedy-objt-Rc0.1-Osn7-CHR0-$v"; done
for x in r_only:exist age_only:age cov_only:cov analytic_lifetime:life; do FAM="$FAM,${x##*:}=a5-${x%%:*}_ts-Rc0.1"; done
[ -f $R/runs/swarmwm/etsi/flags/closed_R0_$tag.done ] && { D="$D,$W/etsi/dumps/closed_R0_$tag.pkl.gz"; FAM="$FAM,etsi=a5-etsi-Rc0.1"; C="$C,etsi"; }
for x in 1 2; do [ -f $R/runs/swarmwm/prm/lock/flags/low${x}_R0_$tag.done ] && D="$D,$W/prm/lock/dumps/low${x}_R0_$tag.pkl.gz"; done      # extra thresholds (lock_rates.sh)
PR=""; for b in ABPRMgBt AB2Ap S q3u ${C//,/ }; do PR="$PR,ABPRMgAp:$b"; done
$PY -I lock_stats.py $O/lock_dev_$tag.json $D --fam "$FAM" --choose "access=$C" --tests ABPRMgAp:ABPRMg,ABPRMgAp:access,ABPRMgAp:greedy \
  --pairs "${PR#,},ABPRMgBt:ABPRMg" --tost ABPRMgAp:ABPRMgBt --procs $P --nboot 10000 > $O/logs/lock_dev_$tag.log 2>&1
echo "exit $?" >> $O/logs/lock_dev_$tag.log
