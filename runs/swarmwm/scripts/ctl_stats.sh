#!/bin/bash
# Statistics sensitivity (post-hoc; workplan amendment 23/12 item 3; stat_sens.py) on the existing dumps:
# rxb design/oof (with SG) and the channel regimes whose reports exist (R0, Li30, Lb30; others when their chunks exist).
# Two readings each: uncharged and charged (ACK + pose telemetry: 320 bit/frame for exact-pose geometry/belief rules).
# usage: ctl_stats.sh [procs=2] [regimes="R0 Li30 Lb30"]
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/chan/ctl
PY=/home/uservutl/envs/semcom-a/bin/python; P=${1:-2}; REGS=${2:-"R0 Li30 Lb30"}; ST=$O/status.log
mkdir -p $O/logs $O/stats; export OMP_NUM_THREADS=1
cd $R/swarmbridge/experiments/swarmwm/w0
say() { echo "$(date '+%F %T') $*" >> $ST; }
waitmem() { while [ $(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo) -lt 3000 ]; do sleep 300; done; }
run() {  # name, args...
  local n=$1; shift
  [ -s $O/stats/$n.json ] && return 0
  waitmem; say "stats $n start"
  $PY -I stat_sens.py $n $O/stats/$n.json "$@" --nboot 1000 --procs $P > $O/logs/stats_$n.log 2>&1
  say "stats $n exit $?"
}
X=a5-rxb
for tag in design oof; do
  PT=$($PY -I -c "import json; print(json.load(open('$R/runs/swarmwm/rxb/matched_$tag.json'))['p_target'])")
  if [ $tag = design ]; then D=$W/w0/planning3_p3base.pkl.gz,$W/w0/planning3_p3a2.pkl.gz,$W/rxb/closed_design.pkl.gz
  else D=$W/a5/gen_oof.pkl.gz,$W/rxb/closed_oof.pkl.gz; fi
  J=$R/runs/swarmwm/rxb/matched_$tag.json,$R/runs/swarmwm/rxb/closed_sg_$tag.json; D=$D,$W/rxb/closed_sg_$tag.pkl.gz
  FAM="S=$X""_S-Rc0.1,SL=$X""_SL-Rc0.1,SG=$X""_SG-Rc0.1,SAB=$X""_SAB-Rc0.1,SLB=$X""_SLB-Rc0.1,SC=$X""_SC-Rc0.1,greedy=greedy-objt-Rc0.1-Osn7,q3u=q3u-Rc0.1,q3uc=q3uc-Rc0.1"
  PAIRS="SL:S,SG:S,SAB:S,SLB:S,SC:S,SAB:SG,SLB:SG,SAB:SLB,SC:SAB"
  for x in S SG SAB SLB SC; do for b in greedy q3u q3uc; do PAIRS="$PAIRS,$x:$b"; done; done
  run rxb_$tag $J $D --p_target $PT --fam "$FAM" --pairs "$PAIRS" --recover SL,SG,SAB,SLB
  run rxb_${tag}_charged $J $D --p_target $PT --fam "$FAM" --pairs "$PAIRS" --recover SL,SG,SAB,SLB \
    --charge_ack --charge_pose --exact_pose SG,SAB,SLB
done
for reg in $REGS; do
  for tag in design oof; do
    Xc="-CH$reg"; V="$Xc-Vack"
    J=$(ls $R/runs/swarmwm/chan/closed_${reg}_${tag}_*.json 2>/dev/null | tr '\n' ',' | sed 's/,$//')
    D=$(ls $W/chan/dumps/closed_${reg}_${tag}_*.pkl.gz 2>/dev/null | tr '\n' ',' | sed 's/,$//')
    [ -z "$J" ] && continue
    PT=$($PY -I -c "import json; print(json.load(open('$R/runs/swarmwm/rxb/matched_$tag.json'))['p_target'])")
    if [ $reg = R0 ]; then
      if [ $tag = design ]; then L=$W/w0/planning3_p3base.pkl.gz,$W/w0/planning3_p3a2.pkl.gz,$W/rxb/closed_design.pkl.gz
      else L=$W/a5/gen_oof.pkl.gz,$W/rxb/closed_oof.pkl.gz; fi
      J=$R/runs/swarmwm/rxb/matched_$tag.json,$R/runs/swarmwm/rxb/closed_sg_$tag.json,$J; D=$L,$W/rxb/closed_sg_$tag.pkl.gz,$D
      FAM="S=$X""_S-Rc0.1,SG=$X""_SG-Rc0.1,SAB=$X""_SAB-Rc0.1,SLB=$X""_SLB-Rc0.1,SLBr=$X""_SLBr-Rc0.1-CHR0-Vack,SC=$X""_SC-Rc0.1,greedy=greedy-objt-Rc0.1-Osn7,q3u=q3u-Rc0.1,q3uc=q3uc-Rc0.1"
      PAIRS="SG:S,SAB:S,SAB:SG,SLB:S,SLBr:S,SLBr:SAB,SC:S,SC:SAB"; REC=SG,SAB,SLB,SLBr; EX=SG,SAB,SLB,SLBr
      for x in S SG SAB SLBr SC; do for b in greedy q3u q3uc; do PAIRS="$PAIRS,$x:$b"; done; done
    else
      FAM="S=$X""_S-Rc0.1$Xc,Sack=$X""_S-Rc0.1$V,SG=$X""_SG-Rc0.1$V,SAB=$X""_SAB-Rc0.1$V,SABp=$X""_SABp-Rc0.1$V,SLB=$X""_SLB-Rc0.1$V,SLBr=$X""_SLBr-Rc0.1$V,SC=$X""_SC-Rc0.1$V,greedy=greedy-objt-Rc0.1-Osn7$Xc,q3u=q3u-Rc0.1$Xc,q3uack=q3u-Rc0.1$V,q3uc=q3uc-Rc0.1$Xc,q3ucack=q3uc-Rc0.1$V"
      PAIRS="Sack:S,SG:S,SG:Sack,SAB:S,SAB:Sack,SAB:SG,SABp:S,SABp:SAB,SLB:S,SLBr:S,SLBr:SLB,SLBr:SAB,SC:S,SC:SAB,SC:SABp,SC:SLBr,SC:SG"
      for x in S Sack SG SAB SABp SLBr SC; do for b in greedy q3u q3uc q3uack q3ucack; do PAIRS="$PAIRS,$x:$b"; done; done
      REC=Sack,SG,SAB,SABp,SLB,SLBr; EX=SG,SAB,SABp,SLB,SLBr
    fi
    run ${reg}_$tag $J $D --p_target $PT --fam "$FAM" --pairs "$PAIRS" --recover $REC
    run ${reg}_${tag}_charged $J $D --p_target $PT --fam "$FAM" --pairs "$PAIRS" --recover $REC \
      --charge_ack --charge_pose --exact_pose $EX
  done
done
say "STATS DONE ($REGS)"
