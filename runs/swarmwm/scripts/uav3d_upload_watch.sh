#!/bin/bash
# Extract UAV3D row zips that arrive outside the download workers:
#   - scp uploads into C:\Users\USER\uav3d_upload (default), or
#   - browser downloads into C:\Users\USER\Downloads (pass the dir as $1; Chrome may name them townXX_rowY-NNN.zip
#     and only renames its .tmp file to .zip when the download has finished).
# A zip is taken only when its size is unchanged for 2 min AND `unzip -l` reads its central directory (stored at the
# end of the file, so a partial file fails). Extract RGB only (-x '*_seg.png') into the UAV3D sweeps dir, write
# <row>.done (same flag as uav3d_download.sh), delete the zip. A zip of a row that is already done is deleted in the
# upload dir and left alone elsewhere. Runs up to 7 days.
# usage: uav3d_upload_watch.sh [watch_dir]
set -u
UP=/mnt/c/Users/USER/uav3d_upload; IN=${1:-$UP}; DST=/home/uservutl/data/uav3d/v1.0/sweeps
LOG=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/logs/uav3d_download.log
tag=$(basename "$IN")
say() { echo "$(date '+%F %T') [watch:$tag] $*" >> "$LOG"; }
say "watcher start ($IN)"; end=$(( $(date +%s) + 7 * 86400 ))
while [ "$(date +%s)" -lt "$end" ]; do
  for z in "$IN"/town*_row*.zip; do
    [ -f "$z" ] || continue
    r=$(basename "$z" | grep -o 'town[0-9]*_row[0-9]*' | head -1); [ -n "$r" ] || continue
    if [ -f "$DST/$r.done" ]; then
      [ "$IN" = "$UP" ] && { say "$r already done, removing upload"; rm -f "$z"; }
      continue
    fi
    s1=$(stat -c %s "$z"); sleep 120; s2=$(stat -c %s "$z" 2>/dev/null || echo 0)
    [ "$s1" = "$s2" ] || continue
    unzip -l "$z" > /dev/null 2>&1 || { say "$r: zip not complete/readable yet ($((s2/1048576)) MB)"; continue; }
    say "$r: extracting $(basename "$z") ($((s2/1073741824)) GB)"
    if unzip -q -o "$z" -x '*_seg.png' -d "$DST" >> "$LOG" 2>&1; then
      n=$(find "$DST/$r" -name '*.png' | wc -l); echo "$n" > "$DST/$r.done"; rm -f "$z"
      say "$r DONE from $tag ($n png, $(du -sh "$DST/$r" | cut -f1)); C: free $(df -BG --output=avail /mnt/c | tail -1 | tr -dc 0-9) GB"
    else say "$r: extract FAILED, zip kept"; fi
  done
  sleep 60
done
