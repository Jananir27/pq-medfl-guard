# Secure HQNN-224 Dirichlet integration — research run package

## What is implemented

- Original HQNN224NativePooled model at 224×224, no direct input resizing.
- **Exact** saved `partition.json` from each corresponding completed plaintext Dirichlet experiment. Each alpha partition is fixed across seeds.
- Five label-wise Dirichlet alpha values (0.1, 0.5, 1, 10, 100), five seeds 42–46, five clients, sample-count-weighted aggregation, two local epochs, Adam 0.003, batch size 8.
- CKKS encrypted client delta updates, ML-DSA signed submissions, per-round signing and verification, sample-count checks and ciphertext-byte binding.
- **In-process, keyless lightweight coordinator** combines the existing `SecureAggregationServer` authentication role and `UntrustedAggregationRole` aggregation role. A **separate trusted, key-owning verifier** independently recomputes and verifies each encrypted aggregate and tests omitted-client rejection. No decryption capability is passed to the coordinator.
- The securely decrypted aggregate determines the next global state. Plaintext evaluation is only a matched reference **on identical client updates in the same round**; it does not train a second independent plaintext model.
- Validation macro-F1 early stopping (max 300, min 50, patience 40, min-delta 0.001). Every new best validation F1 produces a checkpoint. No model selection uses test data.
- A one-command parallel batch launcher with a safe dry-run, separate logs, and skip-only-fully-completed behavior.

## Important limitations

This is an **in-process simulation**, not an independently deployed network coordinator. It is not a threshold-key or zero-knowledge verification implementation. Coordinator and trusted verifier are distinct *logical roles* within the same Python process; the verifier retains CKKS decryption ability. Do not claim network adversary isolation or that the server lacks all secret keys unless the architecture is deployed as separate trust domains. Cryptographic correctness is independently checked inside the experiment; the original 20-case security attack suite remains a separate evaluation, not automatically rerun for every alpha.

This package has been syntax checked and unit tested with synthetic stand-ins. **Actual Pyfhel, ML-DSA, PennyLane, and PathMNIST runs must be tested on Gorina11** before full execution. The saved original module paths must be available in `~/medical_fl`.

## Upload and unpack

Upload the ZIP into `~/medical_fl`, then:

```bash
cd ~/medical_fl
conda activate pyfhel_build
unzip -n HQNN224_Secure_Dirichlet_Integration.zip -d .
```

**Do not** `unzip -o` over any existing files. Only new secure-specific files are included in the package.

## Preflight (no data loading or training)

```bash
PYTHONPATH="$PWD" python experiments/high_resolution/hqnn224_secure_dirichlet_earlystop.py --alpha 0.1 --seed 42 --check-only
python tools/run_secure_dirichlet_batch.py --dry-run --workers 2
```

Preflight checks the saved plaintext partition and Python dependencies but does not verify CKKS execution.

## Single smoke test (creates isolated `smoke_` outputs)

Check there is no other training job, then:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
PYTHONPATH="$PWD" python -u experiments/high_resolution/hqnn224_secure_dirichlet_earlystop.py \
    --alpha 0.1 --seed 42 --max-rounds 1 --min-rounds 1 \
    --patience 1 --tag smoke --torch-threads 2
```

This run must print `[EXPERIMENT COMPLETED]`, CKKS error within tolerance, signature verification, `omission_rejected`, and a saved best checkpoint. If it fails, inspect its dedicated smoke output and fix the issue; do not begin the full batch.

## Pilot: two real experiments

Start with alpha=0.1 seed=42 and alpha=100 seed=42, two parallel workers:

```bash
mkdir -p results/high_resolution/native224_secure_dirichlet_logs
nohup python -u tools/run_secure_dirichlet_batch.py \
    --workers 2 --seeds 42 --alphas 0.1 100 \
    > results/high_resolution/native224_secure_dirichlet_logs/pilot_queue.log \
    2>&1 < /dev/null &
echo "Pilot PID: $!"
```

Monitor:

```bash
tail -n 20 results/high_resolution/native224_secure_dirichlet_logs/pilot_queue.log
tail -n 10 results/high_resolution/native224_secure_dirichlet_logs/alpha0.1_seed42.log
free -h
ps -u "$USER" -o pid,etime,stat,%cpu,rss,args --sort=-rss | head -15
```

## Full batch (4 workers only after pilot confirms stability and UiS policy permits)

```bash
nohup python -u tools/run_secure_dirichlet_batch.py --workers 4 \
  > results/high_resolution/native224_secure_dirichlet_logs/full_queue.log \
  2>&1 < /dev/null &
echo "Queue PID: $!"
```

The queue skips completed pilot runs; it will NOT overwrite incomplete results. If an interrupted partial output exists, inspect and archive it manually before retrying (the script does not resume an interrupted run).

Memory note: `medmnist` currently loads full high-resolution train/val arrays for each process, so four workers can require >56 GiB RAM before training/crypto buffers. Available machine memory is not necessarily a personal scheduling allocation. Limit PyTorch and BLAS threads to avoid oversubscription.

## Output locations

- `results/high_resolution/native224_secure_dirichlet_fedavg/alpha{alpha}_seed{seed}/history.csv`
- `results/high_resolution/native224_secure_dirichlet_fedavg/alpha{alpha}_seed{seed}/summary.json`
- `results/high_resolution/native224_secure_dirichlet_fedavg/alpha{alpha}_seed{seed}/partition_reference.json`
- `checkpoints/high_resolution/native224_secure_dirichlet_fedavg/alpha{alpha}_seed{seed}/best_val_macro_f1.pt`
- `results/high_resolution/native224_secure_dirichlet_logs/alpha{alpha}_seed{seed}.log`

The plaintext folders are never modified. Selected checkpoints include no secret keys.

## After training

Check `summary.json` existence for all 25 runs. Then independently test all secure best-val-F1 checkpoints on the official PathMNIST test split, with no retraining and no test-based model selection. Compare matched alpha/seed independent test results against the already-completed plaintext results, and report CKKS numerical error, signature/aggregate checks, cryptographic seconds and transmitted bytes. Prepare the final research notebook and report from validated results.
