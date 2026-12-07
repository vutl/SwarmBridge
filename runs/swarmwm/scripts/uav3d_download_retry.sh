#!/bin/bash
# Retry uav3d_download.sh every hour (Google Drive quota "too many users") until every requested file is done.
# Usage: uav3d_download_retry.sh <max_tries> <path-in-drive> ...
DIR=$(cd "$(dirname "$0")" && pwd); N=$1; shift
for i in $(seq 1 "$N"); do
  bash "$DIR/uav3d_download.sh" "$@"
  left=0; for f in "$@"; do [ -f "/home/uservutl/data/uav3d/$f.done" ] || left=$((left+1)); done
  echo "$(date -Is) retry round $i: $left file(s) left" >> "$DIR/../logs/uav3d_download.log"
  [ "$left" -eq 0 ] && break
  sleep 3600
done
