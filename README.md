# PQ-MedFL-Guard

## Secure Federated Hybrid Quantum Neural Networks for Medical Image Classification

**DAT620 – Project in Computer Science | University of Stavanger**  
**Author:** Janani Raghu  
**Supervisor:** Prof. Ferhat Özgür Çatak

This repository contains the experimental development of a hybrid quantum neural network (HQNN) for medical image classification, including earlier exploratory experiments and the final native-resolution HQNN-224 Dirichlet non-IID study. Earlier scripts and results are retained as research history; they are not required to reproduce the final comparison.

The final study compares plaintext sample-weighted FedAvg against CKKS encrypted aggregation with ML-DSA-65 authentication and trusted aggregate verification. The coordinator and verifier are logical roles within one process. The prototype does not establish quantum advantage, independently deployed key isolation, or production-ready security.

## 1. Final experiment configuration

| Setting | Value |
|---|---|
| Dataset | MedMNIST PathMNIST, native 224 × 224 RGB images |
| Model | HQNN224NativePooled, 4,601 trainable parameters |
| Quantum circuit | 4 qubits, 2 strongly entangling layers |
| Quantum backend | PennyLane `lightning.qubit` (CPU) |
| Classes / clients | 9 / 5 |
| Training / validation / independent test | 1,000 / 200 / 7,180 images |
| Dirichlet alpha | 0.1, 0.5, 1, 10, 100 |
| Model seeds | 42, 43, 44, 45, 46 |
| Experiment matrix | 25 plaintext + 25 secure runs |
| Local training | 2 epochs, batch size 8, Adam, learning rate 0.003 |
| Early stopping | Maximum 300 rounds, minimum 50, patience 40, minimum improvement 0.001 |
| Checkpoint selection | Highest observed validation macro-F1 |
| Secure aggregation | CKKS: n = 16384, scale = 2^40, modulus bits [60, 40, 40, 60] |
| Authentication | ML-DSA-65 |

The secure runs reuse the corresponding saved plaintext client partitions. The independent official test set is used only after validation-based checkpoint selection. The earlier experiments are not part of the final 50-run matrix.

## 2. Main analysis notebook (start here)

`notebooks/HQNN224_Final_Scientific_Comparison_Clear_Vector_PDF.ipynb`

This is the designated final analysis notebook for the HQNN-224 scientific comparison. The saved training histories and independent-test metrics are the inputs for the final analysis. The associated generated CSV, LaTeX, PDF and PNG artifacts are stored in:

`results/high_resolution/final_hqnn_comparison/`

### Required saved inputs

| Directory | Contents / purpose |
|---|---|
| `results/high_resolution/native224_dirichlet_fedavg/` | Plaintext training histories, summaries and saved partitions |
| `results/high_resolution/native224_secure_dirichlet_fedavg/` | Secure training histories, summaries and aggregation/security measurements |
| `results/high_resolution/native224_dirichlet_test/` | Plaintext independent-test outputs |
| `results/high_resolution/native224_secure_dirichlet_test/` | Secure independent-test outputs |

Retain the original `history.csv`, `summary.json`, `partition.json` (where present), and independent-test result files for every run. In particular, retain the updated secure `alpha10_seed45` history and summary corresponding to the final report (89 rounds, rather than the earlier 117-round run).

To inspect the saved metrics and figures, no training is necessary. To regenerate the notebook analysis, use the project environment and the four saved result directories above. Check the notebook's project-root configuration before executing its cells. A circuit-generation cell may also need the model implementation and PennyLane. Existing trained checkpoints are needed for independent-test reevaluation, not for reading saved result files.

## 3. Source files required for the final study

All paths are relative to the repository root. This is a guide to the final workflow, not a list of files to delete.

| File | Purpose |
|---|---|
| `config.py` | Shared configuration and CKKS parameters |
| `model_qnn.py` | Base hybrid CNN/quantum architecture |
| `experiments/high_resolution/hqnn224_native_pooled.py` | Native 224 × 224 HQNN with adaptive feature pooling |
| `experiments/high_resolution/hqnn224_noniid_fedavg_earlystop.py` | Plaintext Dirichlet FedAvg training and validation-based early stopping |
| `experiments/high_resolution/hqnn224_secure_dirichlet_earlystop.py` | Secure Dirichlet training, encrypted aggregation, verification and fidelity measurements |
| `experiments/high_resolution/pq_pathmnist224_end_to_end_verification.py` | Shared security/verification helpers imported by secure training |
| `experiments/high_resolution/eval_native224_dirichlet_test.py` | Independent plaintext checkpoint evaluation |
| `experiments/high_resolution/eval_native224_secure_dirichlet_test.py` | Independent secure checkpoint evaluation |
| `server.py`, `client.py` | Shared FL and server-side security implementation |
| `src/security/ckks_utils.py` | CKKS context, encryption, aggregation and decryption |
| `src/security/mldsa_utils.py` | ML-DSA signing and verification |
| `src/security/submission.py` | Authenticated submission construction and checks |
| `src/federated/model_utils.py` | Model state flattening and shared aggregation utilities |
| `src/data/dataset_highres.py`, `src/cnn/model_highres.py`, `src/utils/experiment_utils.py` | Transitive dependencies of the shared verification helper |
| `tools/run_all_dirichlet.sh` | Plaintext 25-run batch launcher (uses `$HOME/medical_fl`) |
| `tools/run_secure_dirichlet_batch.py` | Secure 25-run batch launcher |
| `requirements.txt` | Base package dependencies |

Keep the package structure and shared `src/` modules intact. Other scripts in `experiments/`, `tools/`, and the repository root document earlier investigations and remain available for reference.

## 4. Environment setup

The final study was developed on the UiS Gorina computing environment. Activate the existing environment if available:

```bash
cd ~/medical_fl
conda activate pyfhel_build
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

The software environment inspected on 15 December 2026 included Python 3.10.21, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124, PennyLane 0.42.3, PennyLane Lightning 0.42.0, Pyfhel 3.4.2, dilithium-py 1.4.0, MedMNIST 3.0.2 and NumPy 1.26.4. These are inspected environment versions, not independently recorded per-run historical snapshots.

For a new environment, install the repository dependencies and the additional quantum and notebook packages (the original `requirements.txt` does not list all of them):

```bash
python -m pip install -r requirements.txt
python -m pip install 'pennylane==0.42.3' 'pennylane-lightning==0.42.0' jupyterlab ipykernel scipy
```

Use a mutually compatible PyTorch/torchvision build. Pyfhel can require platform-specific compiler/build dependencies; the commands above are not a guaranteed cross-platform installation recipe. For closest reproducibility, match the inspected environment versions. The PathMNIST-224 data must be locally available or downloaded through MedMNIST; training scripts support `--data-root`.

## 5. Reproduce the analysis without training

From the project root, using the activated environment:

```bash
jupyter lab
```

Open `notebooks/HQNN224_Final_Scientific_Comparison_Clear_Vector_PDF.ipynb`, select the project Python kernel, verify the project-root path in the notebook, and run the cells. The notebook produces the scientific comparison from saved outputs, including validation learning curves, test macro-F1/accuracy, seed-paired comparisons, Dirichlet class distributions, CKKS fidelity, and cryptographic/communication overhead. The generated report artifacts are in `results/high_resolution/final_hqnn_comparison/`.

## 6. Reproduce the experiments from scratch (optional)

The following commands are for reproducing training, not for viewing the existing report. Use an independent reproduction copy with empty training output/checkpoint locations. Do not remove or overwrite the original experiment results. Run from the repository root with the project environment active.

### 6.1 Plaintext Dirichlet FedAvg

Example single run:

```bash
python -u experiments/high_resolution/hqnn224_noniid_fedavg_earlystop.py \
  --alpha 0.1 --seed 42 --max-rounds 300 --min-rounds 50 \
  --patience 40 --min-delta 0.001 --local-epochs 2 --batch-size 8
```

For all 25 combinations, run the following loop in the reproduction copy (the provided `tools/run_all_dirichlet.sh` is an alternative when working in its hard-coded `$HOME/medical_fl` location):

```bash
for seed in 42 43 44 45 46; do
  for alpha in 0.1 0.5 1 10 100; do
    python -u experiments/high_resolution/hqnn224_noniid_fedavg_earlystop.py \
      --alpha "$alpha" --seed "$seed" --max-rounds 300 --min-rounds 50 \
      --patience 40 --min-delta 0.001 --local-epochs 2 --batch-size 8 || exit 1
  done
done
```

This produces the plaintext histories, summaries, client partitions and best-validation checkpoints.

### 6.2 Secure Dirichlet FedAvg

Run after the corresponding plaintext partitions exist. Example single run:

```bash
python -u experiments/high_resolution/hqnn224_secure_dirichlet_earlystop.py \
  --alpha 0.1 --seed 42 --max-rounds 300 --min-rounds 50 \
  --patience 40 --min-delta 0.001 --local-epochs 2 --batch-size 8
```

To run the complete secure matrix:

```bash
python tools/run_secure_dirichlet_batch.py --workers 2 --dry-run
python tools/run_secure_dirichlet_batch.py --workers 2
```

### 6.3 Independent official test evaluation

The plaintext and secure evaluators use validation-selected checkpoints, not the best test scores. Check the accepted CLI options before running:

```bash
python experiments/high_resolution/eval_native224_dirichlet_test.py --help
python experiments/high_resolution/eval_native224_secure_dirichlet_test.py --help
```

For plaintext, verify checkpoint metadata and then evaluate (add `--download` if the test data are absent):

```bash
python experiments/high_resolution/eval_native224_dirichlet_test.py --check-only
python -u experiments/high_resolution/eval_native224_dirichlet_test.py
```

For secure evaluation, use the secure evaluator and its documented CLI options. Ensure the secure checkpoints and training summaries are available before execution.

Expected checkpoint directories:

```text
checkpoints/high_resolution/native224_dirichlet_fedavg/
checkpoints/high_resolution/native224_secure_dirichlet_fedavg/
```

Each completed training run should have a `best_val_macro_f1.pt` checkpoint in its alpha/seed subdirectory. Model checkpoints (`*.pt`, `*.pth`) are excluded from Git by the original `.gitignore`; they must be retained separately or regenerated for independent-test reevaluation. Saved test metrics remain sufficient for analyzing the recorded experiment outcomes without reevaluating the models.

## 7. Final report artifacts and limitations

The final comparison output directory contains the report figures, training and independent-test summaries, seed-matched comparisons, additional metrics, and cryptographic overhead measurements. Keep the raw per-run results as well as these generated artifacts for traceability.

The reported matrix contains 3,160 plaintext rounds and 3,053 secure rounds. Reproducing the analysis should use the corrected final secure alpha=10, seed=45 retry rather than the superseded run. Earlier experiments have different resolutions, architectures, and training protocols and are not controlled baselines for the final comparison.

All experiments are research simulations. The secure protocol uses a logically keyless coordinator and a trusted verifier in one process. ML-DSA authenticates submissions; it does not prevent an authorized client from signing a malicious update. CKKS aggregation accuracy and omission rejection are measured within the experimental setting, not a proof of arbitrary malicious-server resistance.

