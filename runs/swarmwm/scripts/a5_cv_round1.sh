#!/bin/bash
# re-run A5 round-1 diagnostics + CV (the first run crashed in decision_eval on fold-local group ids) on a frozen
# copy of the round-1 label cache, into offline_round1.json
R=/mnt/c/Users/USER/Documents/SwarmBridge; W=/home/uservutl/work/swarmwm; O=$R/runs/swarmwm/a5
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A5_THREADS=1
[ -f $W/a5/labels_round1.npz ] || cp $W/a5/labels.npz $W/a5/labels_round1.npz
cd $R/swarmbridge/experiments/swarmwm/w0
A5_CACHE=$W/a5/labels_round1.npz A5_RESFILE=offline_round1.json /home/uservutl/envs/semcom-a/bin/python -I a5_analyse.py --stage diag > $O/logs/cv_round1.log 2>&1
A5_CACHE=$W/a5/labels_round1.npz A5_RESFILE=offline_round1.json /home/uservutl/envs/semcom-a/bin/python -I a5_analyse.py --stage cv >> $O/logs/cv_round1.log 2>&1
echo "EXIT $?" >> $O/logs/cv_round1.log
