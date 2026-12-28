#!/bin/bash
# Relaunch of prm2_matched.sh without part 1 (28/12): the 32 lossy label scenes of part 1 were generated with the wrong OBJ-T
# normalisation (predictive-receiver-model.md s9.11). Labels of the 93 December scenes and part 2 use the December inputs,
# whose statistics are those of the network. OBJT_NORM=tracks: `labelcheck` reproduces one old 32-scene file; for the
# December inputs both settings give the same statistics. usage: prm2_matched_p2.sh [procs] [jobs]
export OBJT_NORM=tracks
exec /bin/bash /mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/scripts/prm2_matched.sh ${1:-3} ${2:-2} "labels p2 sum"
