#!/bin/bash
# Extract the browser-downloaded UAV3D v1.0 archives into WSL ext4 (~/data/uav3d), skipping *_seg.png (not used).
# Metadata zip -> ~/data/uav3d/v1.0/...; row zips -> ~/data/uav3d/v1.0/sweeps/<town_row>/...
set -u
SRC=/mnt/c/Users/USER/Documents/SwarmBridge/data/uav3d_v1.0
DST=/home/uservutl/data/uav3d
LOG=$(cd "$(dirname "$0")" && pwd)/../logs/uav3d_extract.log
mkdir -p "$DST/v1.0/sweeps"
echo "$(date -Is) start" >> "$LOG"
if [ ! -f "$DST/v1.0.meta.done" ]; then
  unzip -q -o "$SRC/v1.0.zip" -d "$DST" >> "$LOG" 2>&1 && touch "$DST/v1.0.meta.done" && echo "$(date -Is) meta done" >> "$LOG"
fi
for z in "$SRC"/town*_row*.zip; do
  r=$(basename "$z" .zip)
  [ -f "$DST/v1.0/sweeps/$r.done" ] && continue
  if unzip -q -o "$z" -x '*_seg.png' -d "$DST/v1.0/sweeps" >> "$LOG" 2>&1; then
    n=$(find "$DST/v1.0/sweeps/$r" -name '*.png' | wc -l)
    echo "$n" > "$DST/v1.0/sweeps/$r.done"; echo "$(date -Is) $r done ($n png)" >> "$LOG"
  else
    echo "$(date -Is) FAIL $r" >> "$LOG"
  fi
done
du -sh "$DST" >> "$LOG"; echo "$(date -Is) EXTRACT_DONE" >> "$LOG"
