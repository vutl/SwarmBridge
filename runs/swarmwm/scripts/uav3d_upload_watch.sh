#!/bin/bash
# Extract UAV3D row zips that the user uploads by scp into C:\Users\USER\uav3d_upload (outside the repo).
# A zip is taken only when its size is unchanged for 2 min AND `unzip -l` reads its central directory (stored at the
# end of the file, so a partial upload fails). Extract RGB only (-x '*_seg.png') into the UAV3D sweeps dir,
# write <row>.done (same flag as uav3d_download.sh), delete the zip. Runs up to 7 days.
set -u
IN=/mnt/c/Users/USER/uav3d_upload; DST=/home/uservutl/data/uav3d/v1.0/sweeps
LOG=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/logs/uav3d_download.log
say() { echo "$(date '+%F %T') [upload] $*" >> "$LOG"; }
say "upload watcher start ($IN)"; end=$(( $(date +%s) + 7 * 86400 ))
while [ "$(date +%s)" -lt "$end" ]; do
  for z in "$IN"/town*_row*.zip; do
    [ -f "$z" ] || continue
    r=$(basename "$z" .zip); [ -f "$DST/$r.done" ] && { say "$r already done, removing upload"; rm -f "$z"; continue; }
    s1=$(stat -c %s "$z"); sleep 120; s2=$(stat -c %s "$z" 2>/dev/null || echo 0)
    [ "$s1" = "$s2" ] || continue
    unzip -l "$z" > /dev/null 2>&1 || { say "$r: zip not complete/readable yet ($((s2/1048576)) MB)"; continue; }
    say "$r: extracting upload ($((s2/1073741824)) GB)"
    if unzip -q -o "$z" -x '*_seg.png' -d "$DST" >> "$LOG" 2>&1; then
      n=$(find "$DST/$r" -name '*.png' | wc -l); echo "$n" > "$DST/$r.done"; rm -f "$z"
      say "$r DONE from upload ($n png, $(du -sh "$DST/$r" | cut -f1))"
    else say "$r: extract FAILED, zip kept"; fi
  done
  sleep 60
done
