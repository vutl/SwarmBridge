#!/bin/bash
# Download selected UAV3D v1.0 files from the official Google Drive folder (README of huiyegit/UAV3D).
# Usage: uav3d_download.sh <path-in-drive> [<path-in-drive> ...]   e.g. v1.0/v1.0.zip  v1.0/sweeps/town10_row1.zip
# Files go to ~/data/uav3d/<path-in-drive>; resumable (skips files whose size matches a finished download marker).
set -u
DIR=$(cd "$(dirname "$0")" && pwd)
LOG=$DIR/../logs/uav3d_download.log
PY=/home/uservutl/envs/uav3d/bin/python
DST=/home/uservutl/data/uav3d
mkdir -p "$DST"
for want in "$@"; do
  id=$(awk -F'\t' -v p="$want" '$2==p{print $1}' "$DIR/uav3d_drive_files.tsv")
  [ -z "$id" ] && { echo "$(date -Is) unknown $want" >> "$LOG"; continue; }
  out="$DST/$want"; mkdir -p "$(dirname "$out")"
  [ -f "$out.done" ] && { echo "$(date -Is) skip $want (done)" >> "$LOG"; continue; }
  echo "$(date -Is) start $want ($id)" >> "$LOG"
  if "$PY" -m gdown --continue -O "$out" "$id" >> "$LOG.raw" 2>&1; then
    sha=$(sha256sum "$out" | cut -c1-64); sz=$(stat -c %s "$out")
    echo "$sz $sha" > "$out.done"; echo "$(date -Is) done $want $sz bytes sha256 $sha" >> "$LOG"
  else
    echo "$(date -Is) FAIL $want (see $LOG.raw)" >> "$LOG"
  fi
done
echo "$(date -Is) ALL_DONE $*" >> "$LOG"
