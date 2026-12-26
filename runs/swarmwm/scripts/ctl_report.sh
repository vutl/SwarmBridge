#!/bin/bash
# 26/12 report for the ledger / own-set-view control arms (ctl_closed.sh stage 2) next to the chan_closed.sh rows.
# Same p_target / arguments as chan_closed.sh report(); only flagged chunks are used. usage: ctl_report.sh "R0 Li30 Lb30" [procs=2]
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; C=$R/runs/swarmwm/chan; O=$C/ctl
PY=/home/uservutl/envs/semcom-a/bin/python; REGS=${1:-"R0 Li30 Lb30"}; P=${2:-2}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $R/swarmbridge/experiments/swarmwm/w0; mkdir -p $O/reports
for reg in $REGS; do for tag in design oof; do
  X="-CH$reg"; V="$X-Vack"
  PT=$($PY -I -c "import json; print(json.load(open('$R/runs/swarmwm/rxb/matched_$tag.json'))['p_target'])")
  J=""; D=""; AD=""; CH=""
  if [ $reg = R0 ]; then
    if [ $tag = design ]; then L=$W/w0/planning3_p3base.pkl.gz,$W/w0/planning3_p3a2.pkl.gz,$W/rxb/closed_design.pkl.gz
    else L=$W/a5/gen_oof.pkl.gz,$W/rxb/closed_oof.pkl.gz; fi
    J="$R/runs/swarmwm/rxb/matched_$tag.json,$R/runs/swarmwm/rxb/closed_sg_$tag.json"; D="$L,$W/rxb/closed_sg_$tag.pkl.gz"
    for f in $C/closed_${reg}_${tag}_*.json; do J="$J,$f"; done
    for f in $W/chan/dumps/closed_${reg}_${tag}_*.pkl.gz; do D="$D,$f"; done
    FAM="S=a5-rxb_S-Rc0.1,SG=a5-rxb_SG-Rc0.1,SAB=a5-rxb_SAB-Rc0.1,SC=a5-rxb_SC-Rc0.1,q3u=q3u-Rc0.1,q3uc=q3uc-Rc0.1"
    AD=$W/chan/actions/${reg}_${tag}
  else
    for f in $C/closed_${reg}_${tag}_*.json; do J="$J,$f"; done; J=${J#,}
    for f in $W/chan/dumps/closed_${reg}_${tag}_*.pkl.gz; do D="$D,$f"; done; D=${D#,}
    FAM="S=a5-rxb_S-Rc0.1$X,Sack=a5-rxb_S-Rc0.1$V,SG=a5-rxb_SG-Rc0.1$V,SAB=a5-rxb_SAB-Rc0.1$V,SC=a5-rxb_SC-Rc0.1$V,q3u=q3u-Rc0.1$X,q3uack=q3u-Rc0.1$V,q3uc=q3uc-Rc0.1$X"
    AD=$W/chan/actions/${reg}_${tag}
  fi
  FAM="$FAM,SCG=a5-rxb_SCG-Rc0.1$V"
  PAIRS="SCG:SG,SCG:SAB,SC:SCG,SCG:S"; REC="SG,SAB,SCG"
  for u in q3u q3uc; do
    for v in SL0 SLG SLG110; do
      if [ -f $O/flags/ctl_${reg}_${tag}_$u$v.done ]; then
        J="$J,$O/runs/ctl_${reg}_${tag}_$u$v.json"; D="$D,$W/chan/ctl/dumps/ctl_${reg}_${tag}_$u$v.pkl.gz"
        FAM="$FAM,$u$v=$u-Rc0.1$X-$v"
        PAIRS="$PAIRS,$u$v:$u,SAB:$u$v,SG:$u$v,S:$u$v"
      else echo "SKIP (no flag) ctl_${reg}_${tag}_$u$v"; fi
    done
  done
  for v in SL0 SLG SLG110; do for u in q3u; do
    PAIRS="$PAIRS,${u}SLG:${u}SL0,${u}SLG110:${u}SL0,${u}SLG110:${u}SLG"; done; done
  J="$J,$O/runs/ctl_${reg}_${tag}_SCG.json"; D="$D,$W/chan/ctl/dumps/ctl_${reg}_${tag}_SCG.pkl.gz"
  J=${J#,}; D=${D#,}
  for c in "" "--charge_ack"; do
    out=$O/reports/report_${reg}_${tag}$([ -n "$c" ] && echo _ack).json
    [ -s $out ] && continue
    $PY -I chan_report.py ctl_${reg}_$tag $out $J $D --p_target $PT --fam "$FAM" --pairs "$PAIRS" --recover "$REC" \
      --actions $AD --nboot 1000 --procs $P $c > $O/logs/ctlreport_${reg}_${tag}$([ -n "$c" ] && echo _ack).log 2>&1
    echo "$(date '+%F %T') ctl report $reg $tag $c exit $?" >> $O/reports/status.log
  done
done; done
echo "$(date '+%F %T') CTLREPORT DONE ($REGS)" >> $O/reports/status.log
