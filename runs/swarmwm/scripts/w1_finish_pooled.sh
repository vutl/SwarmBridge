#!/bin/bash
# Resume the interrupted official cross-check from saved tracking predictions.
set -euo pipefail
S=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
R=$(cd "$S/../../.." && pwd)
W="$HOME/work/swarmwm/w1"
O="$R/runs/swarmwm/w1"
L="$R/runs/swarmwm/logs"
P="$R/swarmbridge/experiments/swarmwm/w1"
PY="$HOME/envs/semcom-a/bin/python"
LEGACY="$HOME/envs/uav3d/bin/python"

exec 9>"$W/w1_finish_pooled.lock"
flock -n 9
exec >> "$L/w1_finish_pooled.log" 2>&1
trap 'status=$?; echo "exit $status $(date -Is)"' EXIT
echo "START pooled official recovery $(date -Is)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 UAV3D_ROOT="$W/db_val"
cd "$HOME/work/uav3d_track"
for j in 0 1 2 3 4; do
    w1_paths+=("$W/json_val/W1-0_tuned_uav$j.json")
    w1d_paths+=("$W/json_val/W1-0d_tuned_uav$j.json")
    pub_paths+=("$W/pub/pub_uav$j/tracking_result.json")
done
for path in "${w1_paths[@]}" "${w1d_paths[@]}" "${pub_paths[@]}"; do test -s "$path"; done
test -s "$O/official_val30.json"
test -s "$O/official_val6.json"
test -s "$W/gt_val.pkl"
join_paths() { local IFS=,; echo "$*"; }
for pid in "$@"; do
    [[ "$pid" =~ ^[1-9][0-9]*$ ]]
    if kill -0 "$pid" 2>/dev/null; then
        echo "Waiting for Q/C job $pid to release memory"
        while kill -0 "$pid" 2>/dev/null; do sleep 30; done
    fi
done
if [[ ! -s "$W/official_pooled_pub.json" ]]; then
    "$LEGACY" -u "$P/official.py" pooled "$O/scenes_val.txt" "$W/official_pooled_pub.tmp.json" \
        "pub=$(join_paths "${pub_paths[@]}")"
    mv "$W/official_pooled_pub.tmp.json" "$W/official_pooled_pub.json"
fi

# The original process printed W1-0's scalar metrics before it was interrupted.
# Its per-threshold arrays were not written; retain only the metrics actually logged.
"$PY" -I - "$L/w1_official_resume.log" "$W/official_pooled_pub.json" "$O/official_pooled.json" <<'PYCODE'
import json
import sys
from pathlib import Path

log, pub, out = map(Path, sys.argv[1:])
prefix = "POOLED W1-0 "
line, = [line for line in log.read_text(encoding="utf-8").splitlines() if line.startswith(prefix)]
w1 = json.loads(line[len(prefix):])
assert {"amota", "ids", "gt"} <= w1.keys() and w1["gt"] == 138315
pub_metrics = json.loads(pub.read_text())["pub"]
temp = out.with_suffix(".tmp.json")
temp.write_text(json.dumps({"W1-0": w1, "pub": pub_metrics}, indent=1) + "\n")
temp.replace(out)
PYCODE

"$PY" -I "$P/xcheck.py" "$W/gt_val.pkl" "$O/scenes_val.txt" "$O/xcheck_val30.json" \
    --official "$O/official_val30.json" --pooled "$O/official_pooled.json" \
    --runs "W1-0=$(join_paths "${w1_paths[@]}")" "W1-0d=$(join_paths "${w1d_paths[@]}")" "pub=$(join_paths "${pub_paths[@]}")"
"$PY" -I "$P/xcheck.py" "$W/gt_val.pkl" "$O/scenes_val_pub6.txt" "$O/xcheck_val6.json" \
    --official "$O/official_val6.json" --runs "W1-0=${w1_paths[0]}" "W1-0d=${w1d_paths[0]}" "pub=${pub_paths[0]}"
