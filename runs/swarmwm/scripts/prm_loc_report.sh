#!/bin/bash
# Reports from existing dumps, no simulation (review of 30/12, item 5: sender-local baselines and pose-cost controls).
#   loc_R0_*         rules of prm_align.sh against planners with the same information access (no private receiver data): q3u / q3uc with
#                    the senders' tracks within 110 m or 75 m of the receiver pose instead of its own set (SLG110, SLG), greedy with SLG / SL0
#   loccost_R0_*     the same with ACK bits and pose telemetry charged (stat_sens.py, broadcast model, 64 bit per receiver-frame)
#   pose_<reg>_*     SAB / SG / SLB with stale, held and extrapolated poses against exact poses (channel-regimes-design.md 8.2)
# usage: prm_loc_report.sh [procs=2] ; DRY=1 prints.   Resumable, launch hidden.
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; PY=/home/uservutl/envs/semcom-a/bin/python; P=${1:-2}; DRY=${DRY:-0}
O=$R/runs/swarmwm/prm/v2n; F=$O/flags; ST=$O/status.log; OA=$R/runs/swarmwm/prm/objective; WA=$W/prm/objective; RV2=$R/runs/swarmwm/prm/v2; WV2=$W/prm/v2
C=$R/runs/swarmwm/chan; CT=$C/ctl/runs; CD=$W/chan/ctl/dumps
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $R/swarmbridge/experiments/swarmwm/w0; mkdir -p $F $O/logs
say() { if [ "$DRY" = 1 ]; then echo "# $*"; else echo "$(date "+%F %T") locrep: $*" >> $ST; fi; }
waitmem() { [ "$DRY" = 1 ] && return 0; local n=0; while true; do local m=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo); [ "$m" -ge 2600 ] && return 0
  [ $((n % 15)) -eq 0 ] && say "waiting for memory before $1 ($m MB)"; n=$((n + 1)); sleep 120; done; }
pt() { $PY -I -c "import json; print(json.load(open('$R/runs/swarmwm/rxb/matched_$1.json'))['p_target'])"; }
run() {   # $1 key, $2 script, rest: arguments
  local key=$1 s=$2; shift 2
  [ -f $F/$key.done ] && return 0
  [ "$DRY" = 1 ] && { echo "[$key] $s $*" | cut -c1-900; ls ${J//,/ } ${D//,/ } 2>&1 | grep -i "no such"; return 0; }
  waitmem $key; say "$key start"
  $PY -I $s $key $O/$key.json "$@" --nboot 1000 --procs $P > $O/logs/$key.log 2>&1; local rc=$?; say "$key exit $rc"; [ $rc -eq 0 ] && touch $F/$key.done
}
say "start (procs $P)"
for tag in oof design; do
  V="-CHR0-Vack"; J="$R/runs/swarmwm/rxb/matched_$tag.json"; FAM=""
  [ $tag = design ] && D="$W/w0/planning3_p3base.pkl.gz,$W/w0/planning3_p3a2.pkl.gz,$W/rxb/closed_design.pkl.gz" || D="$W/a5/gen_oof.pkl.gz,$W/rxb/closed_oof.pkl.gz"
  for x in ap:ABPRMg:Ap ap:AB2:Ap bt:ABPRMg:Bt; do IFS=: read s r u <<< "$x"
    J="$J,$OA/closed_R0_${tag}_${s}_$r.json"; D="$D,$WA/dumps/closed_R0_${tag}_${s}_$r.pkl.gz"; FAM="$FAM,$r$u=a5-prm_$r$u-Rc0.1$V"; done
  J="$J,$RV2/closed_R0_${tag}_ABPRMg.json"; D="$D,$WV2/dumps/closed_R0_${tag}_ABPRMg.pkl.gz"; FAM="$FAM,ABPRMg=a5-prm_ABPRMg-Rc0.1$V"
  FAM="$FAM,S=a5-rxb_S-Rc0.1,SAB=a5-rxb_SAB-Rc0.1,SC=a5-rxb_SC-Rc0.1,greedy=greedy-objt-Rc0.1-Osn7,q3u=q3u-Rc0.1"
  PR=""
  for x in q3u:SLG110 q3uc:SLG110 q3u:SLG greedy:SL0 greedy:SLG; do u=${x%%:*} v=${x##*:}
    J="$J,$CT/ctl_R0_${tag}_$u$v.json"; D="$D,$CD/ctl_R0_${tag}_$u$v.pkl.gz"
    [ $u = greedy ] && FAM="$FAM,$u$v=greedy-objt-Rc0.1-Osn7-CHR0-$v" || FAM="$FAM,$u$v=$u-Rc0.1-CHR0-$v"
    for a in ABPRMgAp ABPRMgBt AB2Ap ABPRMg SAB; do PR="$PR,$a:$u$v"; done; PR="$PR,$u$v:$u"; done
  PR=${PR//,q3ucSLG110:q3uc/}; FAM=${FAM#,}; PR=${PR#,}
  run loc_R0_$tag chan_report.py $J $D --p_target $(pt $tag) --fam "$FAM" --pairs "$PR"
  run loccost_R0_$tag stat_sens.py $J $D --p_target $(pt $tag) --fam "$FAM" --pairs "$PR,ABPRMgAp:greedy,ABPRMgAp:q3u,ABPRMgAp:S" --charge_ack --charge_pose \
    --exact_pose ABPRMgAp,AB2Ap,ABPRMgBt,ABPRMg,SAB,q3uSLG110,q3ucSLG110,q3uSLG,greedySLG
  for reg in R0 Lb30; do
    if [ $reg = R0 ]; then J="$R/runs/swarmwm/rxb/matched_$tag.json,$R/runs/swarmwm/rxb/closed_sg_$tag.json"; E=""
      [ $tag = design ] && D="$W/rxb/closed_design.pkl.gz,$W/rxb/closed_sg_$tag.pkl.gz" || D="$W/rxb/closed_oof.pkl.gz,$W/rxb/closed_sg_$tag.pkl.gz"
    else J=""; D=""; E="-CH$reg-Vack"; for r in S SG SAB SLB SC; do J="$J,$C/closed_${reg}_${tag}_$r.json"; D="$D,$W/chan/dumps/closed_${reg}_${tag}_$r.pkl.gz"; done; J=${J#,}; D=${D#,}; fi
    ES=$E; [ $reg = Lb30 ] && ES="-CH$reg"
    FAM="S=a5-rxb_S-Rc0.1$ES,SC=a5-rxb_SC-Rc0.1$E"; PR=""
    for r in SG SAB SLB; do FAM="$FAM,$r=a5-rxb_$r-Rc0.1$E"
      for v in POs2 POh4 POv2 POw4; do J="$J,$CT/ctl_${reg}_${tag}_$r$v.json"; D="$D,$CD/ctl_${reg}_${tag}_$r$v.pkl.gz"
        FAM="$FAM,$r$v=a5-rxb_$r-Rc0.1-CH$reg-Vack-$v"; PR="$PR,$r$v:$r"; [ $r != SG ] && PR="$PR,$r$v:S"; done; done
    run pose_${reg}_$tag chan_report.py $J $D --p_target $(pt $tag) --fam "$FAM" --pairs "${PR#,}"
  done
done
say "LOC REPORTS DONE"
