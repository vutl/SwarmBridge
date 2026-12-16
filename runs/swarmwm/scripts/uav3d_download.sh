#!/bin/bash
# Download + extract the remaining UAV3D v1.0 rows (RGB only; *_seg.png skipped as in uav3d_extract.sh):
# curl (drive.usercontent endpoint) -> zip in WSL ext4 -> unzip -x '*_seg.png' -> delete zip.
# - Google Drive applies a per-file download quota ("too many users ... recently"): a row that fails is skipped and
#   retried in the next pass; passes repeat every PASS_SLEEP s for up to DAYS days.
# - Several workers can run this script at once: a row is claimed with an atomic mkdir lock.
# - Download: plain curl on the drive.usercontent endpoint; the quota is respected (no workaround), a blocked row
#   waits for the next pass (gdown -c had merged a stale partial into a corrupt 280 MB zip, so gdown is not used).
# - The WSL disk (ext4.vhdx) lives on C:, so the HOST free space is the limit: before each row the script checks C:
#   free space (df /mnt/c) and stops if it is below MIN_FREE_GB + ZIP_GB.
# usage: uav3d_download.sh            (log: runs/swarmwm/logs/uav3d_download.log)
set -u
IDS=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/scripts/uav3d_drive_files.tsv
COPIES=/mnt/c/Users/USER/uav3d_upload/uav3d_drive_copies.tsv          # outside the repo (personal Drive IDs)
DST=/home/uservutl/data/uav3d/v1.0/sweeps; ZIP=/home/uservutl/data/uav3d_zips; LCK=$ZIP/locks
LOG=/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/logs/uav3d_download.log
MIN_FREE_GB=${MIN_FREE_GB:-45}; ZIP_GB=${ZIP_GB:-60}      # 60 = up to 3 concurrent 19 GB zips
PASS_SLEEP=${PASS_SLEEP:-900}; DAYS=${DAYS:-7}
ORDER="town03_row2 town06_row2 town07_row2 town10_row2 town03_row3 town06_row3 town07_row3 town10_row4 town03_row4 town06_row4 town07_row4 town10_row5 town03_row5 town06_row5 town07_row5 town10_row3"
mkdir -p "$ZIP" "$DST" "$LCK"
say() { echo "$(date '+%F %T') [w$$] $*" >> "$LOG"; }
end=$(( $(date +%s) + DAYS * 86400 ))
say "worker start"
while [ "$(date +%s)" -lt "$end" ]; do
  left=0
  for r in $ORDER; do
    [ -f "$DST/$r.done" ] && continue
    left=$((left + 1))
    if ! mkdir "$LCK/$r" 2>/dev/null; then                 # another worker has it ...
      # ... unless that worker died (e.g. killed with its launching session): no process mentions the row
      # (curl/unzip/find/du all carry it in their command line) on two checks at least 10 min apart -> reclaim.
      if pgrep -f "uav3d_zips/$r.zip|sweeps/$r" > /dev/null; then rm -f "$LCK/$r.suspect"; continue; fi
      if [ ! -f "$LCK/$r.suspect" ]; then touch "$LCK/$r.suspect"; continue; fi
      [ $(( $(date +%s) - $(stat -c %Y "$LCK/$r.suspect") )) -ge 600 ] || continue
      say "$r: stale lock (no process for >=10 min) -> reclaimed"; rm -f "$LCK/$r.suspect"
    fi
    free=$(df -BG --output=avail /mnt/c | tail -1 | tr -dc 0-9)
    if [ "$free" -lt $((MIN_FREE_GB + ZIP_GB)) ]; then
      say "SPACE STOP: C: free ${free} GB < ${MIN_FREE_GB}+${ZIP_GB} GB (before $r)"; rmdir "$LCK/$r"
      touch "$ZIP/SPACE_STOP"; exit 0
    fi
    # Google's documented workaround for a quota-blocked shared file: a copy in the user's own Drive (folder
    # uav3d_transfer, link-shared by the user). Copy IDs (row<TAB>id) are listed in uav3d_drive_copies.tsv.
    id=$(grep -P "^$r\t" "$COPIES" 2>/dev/null | cut -f2 | head -1)
    [ -n "$id" ] || id=$(grep "sweeps/$r.zip" "$IDS" | cut -f1)
    say "$r download start (C: free ${free} GB)"
    # While Drive's download quota is active the server returns its "Quota exceeded" HTML page: the PK check
    # rejects it and the row is retried in the next pass.
    url="https://drive.usercontent.google.com/download?id=${id}&export=download&confirm=t"
    if curl -sS -L --fail --retry 5 --retry-delay 60 -C - -o "$ZIP/$r.zip" "$url" > "$LOG.$r.gdown" 2>&1 \
       && [ "$(head -c 2 "$ZIP/$r.zip")" = "PK" ]; then
      sz=$(du -BG "$ZIP/$r.zip" | cut -f1)
      if unzip -q -o "$ZIP/$r.zip" -x '*_seg.png' -d "$DST" >> "$LOG" 2>&1; then
        n=$(find "$DST/$r" -name '*.png' | wc -l)
        echo "$n" > "$DST/$r.done"
        say "$r DONE (zip $sz, $n png, $(du -sh "$DST/$r" | cut -f1)); C: free $(df -BG --output=avail /mnt/c | tail -1 | tr -dc 0-9) GB"
      else
        say "$r extract FAILED (zip $sz) -> retry next pass"
      fi
    else
      say "$r download error ($(du -h "$ZIP/$r.zip" 2>/dev/null | cut -f1) kept for resume): $(tail -1 "$LOG.$r.gdown")"
      [ "$(head -c 2 "$ZIP/$r.zip" 2>/dev/null)" = "PK" ] || rm -f "$ZIP/$r.zip"
      # Drive answers an open-ended resume request (Range: bytes=N-) with a full 200 response, so curl -C - fails
      # with error 33 and the partial can never be completed: drop it and restart the row from byte 0.
      grep -q "(33)" "$LOG.$r.gdown" && { rm -f "$ZIP/$r.zip"; say "$r: resume unsupported -> partial dropped, restart from 0"; }
      rmdir "$LCK/$r"; continue
    fi
    rm -f "$ZIP/$r.zip"
    rmdir "$LCK/$r"
  done
  [ "$left" -eq 0 ] && { say "ALL ROWS DONE; $(du -sh /home/uservutl/data/uav3d | cut -f1)"; exit 0; }
  say "pass end, $left rows left; sleep ${PASS_SLEEP}s"
  for _ in $(seq $((PASS_SLEEP / 60))); do                 # wake early when a new copy ID is added
    [ "$COPIES" -nt "$ZIP/.last_pass" ] && break; sleep 60
  done
  touch "$ZIP/.last_pass"
done
say "worker deadline reached"
