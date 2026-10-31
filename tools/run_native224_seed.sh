#!/usr/bin/env bash
set -euo pipefail

seed="$1"
cd "$HOME/medical_fl"

out="results/high_resolution/native224_earlystop/seed${seed}"
checkpoint="checkpoints/high_resolution/native224_earlystop/seed${seed}"

if [[ -e "$out/history.csv" || -e "$out/run.log" ||
      -e "$out/summary.json" ||
      -e "$checkpoint/best_val_loss.pt" ]]; then
    echo "SKIP seed $seed: existing experiment files found"
    exit 0
fi

mkdir -p "$out"

/usr/bin/time -p -o "$out/total_timing.txt" \
  env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  PYTHONPATH="$PWD" python -u \
  experiments/high_resolution/hqnn224_native_pooled_earlystop.py \
  --seed "$seed" \
  --max-epochs 1000000 \
  --patience 100 \
  > "$out/run.log" 2>&1

echo "Seed $seed finished successfully"
