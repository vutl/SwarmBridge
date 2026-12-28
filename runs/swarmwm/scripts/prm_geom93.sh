#!/bin/bash
# geometry ablation inputs of the 93 December scenes (prm_geom.py, predictive-receiver-model.md s10.4). usage: prm_geom93.sh [procs=3]
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/prm/objective
export OMP_NUM_THREADS=1 PLAN_VALID=$R/runs/swarmwm/planning3/validity.json A5_RX=c0.1 PRM_CH=R0
mkdir -p $O/logs; cd $R/swarmbridge/experiments/swarmwm/w0
/home/uservutl/envs/semcom-a/bin/python -I prm_geom.py $W/det_train $R/runs/swarmwm/prm/matched/tb_m93.json $W/gt/gt_tracks_train.npz \
  /home/uservutl/data/uav3d/v1.0 $W/w0/tracks_train_m0.npz $W/w0/run1/objt_s0.pt $W/prm/objective/geom_summary.json --max_scenes 0 --procs ${1:-3} \
  --nboot 1 --arms O-OBJT > $O/logs/geom93.log 2>&1
echo "$(date '+%F %T') geom93 exit $? ($(ls $W/prm/objective/geom/geom_scene_*.npz | wc -l) of 93 files)" >> $O/status.log
