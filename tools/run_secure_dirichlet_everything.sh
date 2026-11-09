#!/usr/bin/env bash
# One-command, unattended orchestrator for HQNN-224 CKKS+ML-DSA Dirichlet runs.
# Stages: all-run preflight -> real 1-round smoke -> 2-worker pilots
#         -> automatic resource check -> remaining 25-run matrix in parallel.
# Stops on any failed validation or incomplete checkpoint; never overwrites.
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TRAINER='experiments/high_resolution/hqnn224_secure_dirichlet_earlystop.py'
QUEUE='tools/run_secure_dirichlet_batch.py'
LOGS='results/high_resolution/native224_secure_dirichlet_logs'
RESULTS='results/high_resolution/native224_secure_dirichlet_fedavg'
CHECKPOINTS='checkpoints/high_resolution/native224_secure_dirichlet_fedavg'
SMOKE='smoke_alpha0.1_seed42'
PYTHON_BIN="${PYTHON_BIN:-python}"
THREADS="${THREADS:-2}"
FULL_WORKERS="${FULL_WORKERS:-4}"
MIN_FREE_GIB="${MIN_FREE_GIB:-100}"

mkdir -p "$LOGS"
exec 9>"$LOGS/.auto_pipeline.lock"
if ! flock -n 9; then
    echo '[STOP] Another secure-Dirichlet automatic pipeline is already running.'
    exit 2
fi

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"
export VECLIB_MAXIMUM_THREADS="$THREADS"

STAGE='initialization'
on_exit() {
    local code=$?
    if (( code != 0 )); then
        echo "[PIPELINE STOPPED] stage=$STAGE exit=$code at $(date -Is)" >&2
        echo "[HELP] See $LOGS/ and $LOGS/auto_pipeline.log" >&2
    fi
}
trap on_exit EXIT

echo "[PIPELINE START] $(date -Is)"
echo "[ENV] root=$ROOT python=$($PYTHON_BIN -c 'import sys; print(sys.executable)') threads=$THREADS"

if [[ ! -f "$TRAINER" || ! -f "$QUEUE" || ! -f config.py ]]; then
    echo '[STOP] Missing training/queue/config Python source. Extract the integration ZIP into ~/medical_fl first.' >&2
    exit 1
fi
if ! [[ "$THREADS" =~ ^[1-9][0-9]*$ && "$FULL_WORKERS" =~ ^[1-4]$ && "$MIN_FREE_GIB" =~ ^[0-9]+$ ]]; then
    echo '[STOP] THREADS must be positive, FULL_WORKERS 1..4 and MIN_FREE_GIB nonnegative.' >&2
    exit 1
fi

STAGE='preflight'
echo '[1/5] Validate Python syntax and all 25 original partitions / output guards'
"$PYTHON_BIN" -m py_compile "$TRAINER" "$QUEUE"
if [[ ! -e "$RESULTS/alpha0.1_seed42" && ! -e "$CHECKPOINTS/alpha0.1_seed42" ]]; then
    "$PYTHON_BIN" "$TRAINER" --alpha 0.1 --seed 42 --check-only
else
    echo '[CHECK] alpha0.1_seed42 already has outputs; queue preflight will validate completion'
fi
"$PYTHON_BIN" "$QUEUE" --dry-run --workers 2

echo '[2/5] One-round genuine CKKS + ML-DSA smoke test'
STAGE='smoke'
SMOKE_OUT="$RESULTS/$SMOKE"
SMOKE_CKPT="$CHECKPOINTS/$SMOKE"
if [[ -e "$SMOKE_OUT" || -e "$SMOKE_CKPT" ]]; then
    if [[ -f "$SMOKE_OUT/summary.json" && -f "$SMOKE_CKPT/best_val_macro_f1.pt" ]]; then
        echo '[SMOKE] Existing smoke outputs found; validating before reuse'
    else
        echo '[STOP] Existing incomplete smoke experiment; do not overwrite.' >&2
        echo "[STOP] Inspect $SMOKE_OUT and $SMOKE_CKPT" >&2
        exit 1
    fi
else
    echo "[SMOKE] Running genuine one-round experiment; log=$LOGS/$SMOKE.log"
    "$PYTHON_BIN" -u "$TRAINER" \
        --alpha 0.1 --seed 42 --max-rounds 1 --min-rounds 1 \
        --patience 1 --min-delta 0.001 --tag smoke \
        --torch-threads "$THREADS" \
        > "$LOGS/$SMOKE.log" 2>&1 || {
            echo "[SMOKE FAILED] Last 35 lines: $LOGS/$SMOKE.log" >&2
            tail -n 35 "$LOGS/$SMOKE.log" >&2
            exit 1
        }
fi

"$PYTHON_BIN" - <<'PY'
import json
from pathlib import Path
r=Path('results/high_resolution/native224_secure_dirichlet_fedavg/smoke_alpha0.1_seed42/summary.json')
c=Path('checkpoints/high_resolution/native224_secure_dirichlet_fedavg/smoke_alpha0.1_seed42/best_val_macro_f1.pt')
if not (r.is_file() and c.is_file()):
    raise SystemExit('[SMOKE FAILED] Missing summary or checkpoint')
s=json.loads(r.read_text())
if not (s.get('completed_rounds')==1 and s.get('partition_reused_exactly') is True
        and s.get('all_omission_checks_rejected') is True
        and 0<=s.get('max_ckks_error_all_rounds',1) <=1e-4
        and s.get('checkpoint_selection')=='best_validation_macro_f1'
        and s.get('prediction_disagreements_total')==0):
    raise SystemExit(f'[SMOKE FAILED] Unexpected security/numeric metrics: {s}')
print('[SMOKE PASSED] ML-DSA submission checks + omission check + CKKS numerical fidelity; zero prediction disagreements')
PY

STAGE='pilots'
echo '[3/5] Run two full secure pilots in parallel (alpha 0.1 and 100, seed 42)'
"$PYTHON_BIN" -u "$QUEUE" --workers 2 --seeds 42 --alphas 0.1 100 \
    --torch-threads "$THREADS" > "$LOGS/pilot_queue.log" 2>&1 || {
        echo "[PILOT FAILED] Last 40 lines: $LOGS/pilot_queue.log" >&2
        tail -n 40 "$LOGS/pilot_queue.log" >&2
        exit 1
    }

STAGE='pilot verification'
"$PYTHON_BIN" - <<'PY'
import csv, json
from pathlib import Path
root=Path('results/high_resolution/native224_secure_dirichlet_fedavg')
ckroot=Path('checkpoints/high_resolution/native224_secure_dirichlet_fedavg')
for alpha in ('0.1','100'):
    name=f'alpha{alpha}_seed42'
    p=root/name
    summary=json.loads((p/'summary.json').read_text())
    if not (ckroot/name/'best_val_macro_f1.pt').is_file():
        raise SystemExit(f'[PILOT FAILED] Missing checkpoint: {name}')
    if not (summary.get('completed_rounds',0)>=50
            and summary.get('partition_reused_exactly') is True
            and summary.get('all_omission_checks_rejected') is True
            and 0<=summary.get('max_ckks_error_all_rounds',1)<=1e-4
            and summary.get('prediction_disagreements_total')==0):
        raise SystemExit(f'[PILOT FAILED] Verification failed: {name}: {summary}')
    rows=list(csv.DictReader((p/'history.csv').open()))
    if len(rows)!=summary['completed_rounds']:
        raise SystemExit(f'[PILOT FAILED] Incomplete history: {name}')
    if any(int(row['prediction_disagreements'])!=0 or row['omission_rejected']!='True'
           or abs(float(row['plain_macro_f1'])-float(row['secure_macro_f1']))>1e-10
           for row in rows):
        raise SystemExit(f'[PILOT FAILED] Paired reference/secure mismatch: {name}')
    print(f'[PILOT PASSED] {name} rounds={summary["completed_rounds"]} '
          f'best_F1={summary["best_val_macro_f1"]:.4f} '
          f'error={summary["max_ckks_error_all_rounds"]:.2e}')
PY

STAGE='resource gate'
echo '[4/5] Check remaining machine resources and choose worker count'
# /proc/meminfo reflects machine memory, not necessarily a user allocation.
AVAILABLE_KIB="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
AVAILABLE_GIB=$((AVAILABLE_KIB/1024/1024))
CPU_COUNT="$(nproc)"
WORKERS="$FULL_WORKERS"
if (( AVAILABLE_GIB < 64 )); then
    echo "[RESOURCE GATE STOP] Only ${AVAILABLE_GIB}GiB available; minimum 64GiB required for two full-image loaders." >&2
    exit 1
fi
if (( WORKERS > 2 && (AVAILABLE_GIB < MIN_FREE_GIB || CPU_COUNT < WORKERS*4) )); then
    WORKERS=2
    echo "[RESOURCE GATE] Falling back to 2 workers: available=${AVAILABLE_GIB}GiB cores=${CPU_COUNT}"
else
    echo "[RESOURCE GATE] Using $WORKERS workers: available=${AVAILABLE_GIB}GiB cores=${CPU_COUNT}"
fi

echo '[5/5] Run remaining secure experiments; existing completed pilots automatically skipped'
STAGE='full secure experiment matrix'
"$PYTHON_BIN" -u "$QUEUE" --workers "$WORKERS" --torch-threads "$THREADS" \
    > "$LOGS/full_queue.log" 2>&1 || {
        echo "[BATCH FAILED] Last 50 lines: $LOGS/full_queue.log" >&2
        tail -n 50 "$LOGS/full_queue.log" >&2
        exit 1
    }

STAGE='final audit'
"$PYTHON_BIN" - <<'PY'
import csv,json
from pathlib import Path
r=Path('results/high_resolution/native224_secure_dirichlet_fedavg')
c=Path('checkpoints/high_resolution/native224_secure_dirichlet_fedavg')
for seed in (42,43,44,45,46):
    for alpha in ('0.1','0.5','1','10','100'):
        name=f'alpha{alpha}_seed{seed}'
        summary_path=r/name/'summary.json'
        checkpoint=c/name/'best_val_macro_f1.pt'
        history=r/name/'history.csv'
        if not (summary_path.is_file() and checkpoint.is_file() and history.is_file()):
            raise SystemExit(f'[FINAL AUDIT FAILED] Missing files: {name}')
        s=json.loads(summary_path.read_text())
        with history.open() as f:
            count=sum(1 for _ in csv.DictReader(f))
        if not (count==s.get('completed_rounds') and s.get('partition_reused_exactly') is True
                and s.get('all_omission_checks_rejected') is True
                and 0 <= s.get('max_ckks_error_all_rounds',1) <= 1e-4
                and s.get('prediction_disagreements_total')==0):
            raise SystemExit(f'[FINAL AUDIT FAILED] Bad security/numeric/history check: {name}')
print('[FINAL AUDIT PASSED] 25/25 secure Dirichlet runs, histories and checkpoints validated')
PY

echo "[PIPELINE COMPLETE] $(date -Is)"
echo '[NEXT] Independently test the 25 selected secure checkpoints, then consolidate the notebook.'
