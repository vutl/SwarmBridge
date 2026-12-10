#!/bin/bash
# Resume r1 after successful aggregation. Keep the failed attempt's logs.
set -euo pipefail
S=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
R=$(cd "$S/../../.." && pwd)
L="$R/runs/swarmwm/logs"
O="$R/runs/swarmwm/w0"
W="$HOME/work/swarmwm/w0"
PY="$HOME/envs/semcom-a/bin/python"
QT="$R/swarmbridge/experiments/swarmwm/w0/qc_train.py"

exec 9>"$W/qc_r1_recover.lock"
flock -n 9
exec >"$L/qc_r1_recover.log" 2>&1
trap 'status=$?; echo "exit $status $(date -Is)"' EXIT
test "$(tail -n 1 "$L/qc_log_dag1.log" | tr -d '\r')" = "exit 0"
test -s "$W/qc_log_train.npz"
test -s "$W/qc_log_dag1.npz"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "START r1 recovery $(date -Is)"
"$PY" -I "$QT" "$W/qc_log_train.npz" "$W/qc_log_dag1.npz" \
    --out_heads "$W/qc_heads_r1.npz" --out_json "$O/qc_train_r1.json" \
    >"$L/qc_train_r1_recover.log" 2>&1
echo "exit 0" >>"$L/qc_train_r1_recover.log"
test -s "$W/qc_heads_r1.npz"

export ISWM_GRID=v2 ISWM_NBOOT=300 ISWM_RATES=1.0,1.5,3.0
arms=()
for delay in d1 rd; do
    for cap in N1 N2 N4 N8 Ninf; do
        for head in Q3 Q7x Lq Lqc Lu L3c; do
            arms+=("$head-$delay-$cap")
        done
    done
done
ISWM_MATCHED="Lqc:L3c,Lq:Q3,Lqc:Q3,Lu:Lqc,Lu:Q3,Q7x:Lq,Q7x:Lu" \
    ISWM_FACTORIAL="" ISWM_HEADS="$W/qc_heads_r1.npz" \
    bash "$S/iswm_run.sh" 0 "$O/iswm_qc_val_r1.json" --procs 1 --nboot 300 \
    --dump "$W/iswm_qc_val_r1.pkl.gz" --arms "${arms[@]}" \
    >"$L/iswm_qc_val_r1_recover.log" 2>&1
echo "exit 0" >>"$L/iswm_qc_val_r1_recover.log"
