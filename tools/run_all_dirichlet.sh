#!/usr/bin/env bash
set -Eeuo pipefail

cd "$HOME/medical_fl"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

SCRIPT="experiments/high_resolution/hqnn224_noniid_fedavg_earlystop.py"
RESULTS="results/high_resolution/native224_dirichlet_fedavg"
CHECKPOINTS="checkpoints/high_resolution/native224_dirichlet_fedavg"
LOGS="results/high_resolution/native224_dirichlet_logs"

mkdir -p "$LOGS"

echo "========================================"
echo "HQNN-224 DIRICHLET EXPERIMENT QUEUE"
echo "Started: $(date)"
echo "Python: $(command -v python)"
echo "========================================"

completed=0
skipped=0

for seed in 42 43 44 45 46; do
    for alpha in 0.1 0.5 1 10 100; do

        name="alpha${alpha}_seed${seed}"
        output="$RESULTS/$name"
        checkpoint="$CHECKPOINTS/$name"
        logfile="$LOGS/$name.log"

        # Skip only fully completed experiments
        if [[ -f "$output/summary.json" &&
              -f "$checkpoint/best_val_macro_f1.pt" ]]; then
            echo "[SKIP] $name already completed"
            skipped=$((skipped + 1))
            continue
        fi

        # Do not overwrite interrupted experiments
        if [[ -e "$output" || -e "$checkpoint" ]]; then
            echo "[STOP] Incomplete existing experiment: $name"
            echo "Inspect the output before restarting."
            exit 1
        fi

        echo ""
        echo "[START] $name at $(date)"

        if python -u "$SCRIPT" \
            --alpha "$alpha" \
            --seed "$seed" \
            --max-rounds 300 \
            --min-rounds 50 \
            --patience 40 \
            --min-delta 0.001 \
            > "$logfile" 2>&1; then

            echo "[DONE] $name at $(date)"
            completed=$((completed + 1))

        else
            code=$?
            echo "[FAILED] $name (exit code $code)"
            echo "Check: $logfile"
            exit "$code"
        fi

    done
done

echo ""
echo "========================================"
echo "ALL EXPERIMENTS PROCESSED"
echo "Newly completed: $completed"
echo "Previously completed: $skipped"
echo "Finished: $(date)"
echo "========================================"
