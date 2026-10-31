#!/usr/bin/env bash
set -euo pipefail

seed="$1"
cd "$HOME/medical_fl"

out="results/high_resolution/native224_secure_fedavg/seed${seed}_rounds40"
ckpt="checkpoints/high_resolution/native224_secure_fedavg/seed${seed}_rounds40"
logdir="results/high_resolution/native224_secure_logs"

if [[ -e "$out" || -e "$ckpt" ||
      -e "$logdir/seed${seed}_40rounds.log" ]]; then
    echo "SKIP seed $seed — existing files found"
    exit 0
fi

echo "Starting secure seed $seed"

OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
/usr/bin/time -p \
  -o "$logdir/seed${seed}_40rounds_timing.txt" \
  env HQNN_SEED="$seed" HQNN_ROUNDS=40 PYTHONPATH="$PWD" \
  python -u \
  experiments/high_resolution/hqnn224_native_secure_fedavg.py \
  > "$logdir/seed${seed}_40rounds.log" 2>&1

echo "Completed secure seed $seed"
