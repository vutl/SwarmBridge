#!/bin/bash
# Run the existing queue with a 30-minute interval between complete passes.
set -euo pipefail
DIR=$(cd "$(dirname "$0")" && pwd)
export PASS_SLEEP=1800
exec bash "$DIR/uav3d_download.sh"
