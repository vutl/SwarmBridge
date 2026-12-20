#!/bin/bash
# Nested label scaling chain (workplan 2026-12-21 s2): sizes 300 -> 500 -> 686 in order, so each smaller nested
# subset is complete (and usable for training) before the next starts. Each stage waits for the full-pool tracks
# itself and skips labels that already exist. 6 procs: a label worker needs ~0.3 GB; leaves room for pref6 (3),
# the frozen-A5 new-row run (6) and receiver-belief work in the 12 GB WSL.
for Z in 300 500 686; do
  bash /mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/scripts/a5_labels_full.sh $Z 6 || exit $?
done
