#!/bin/bash
# runs a5_gen_analyse.sh for each a5_gen.sh stage as soon as it is done (resumable via matched_<tag>.done flags)
F=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/a5/gen; S=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/scripts
for T in tiesafe oof insample oof_oracle; do
  until [ -f $F/$T.done ]; do sleep 180; done
  [ -f $F/matched_$T.done ] || bash $S/a5_gen_analyse.sh $T
done
touch $F/gen_all.flag
