# PQ-MedFL-Guard
## Secure Federated Learning with Hybrid Quantum Neural Networks for Medical Image Classification

A research framework investigating **Hybrid Quantum Neural Networks (HQNNs)** for medical image classification under federated learning, with **CKKS encrypted aggregation**, **ML-DSA authenticated submissions**, and a lightweight trusted coordinator.

The project explores model performance, federated optimization, teacher-guided training, cryptographic execution overhead, and adversarial submission rejection.

> Research prototype. This project does not establish quantum computational advantage, post-quantum security for CKKS, or protection against an arbitrarily malicious aggregation server.

## 1. Research Objectives

1. Compare a classical CNN with single-client and five-client HQNN configurations.
2. Investigate initialization, knowledge distillation, and supervised warmup.
3. Evaluate federated HQNN performance across multiple random seeds.
4. Integrate encrypted aggregation and authenticated client submissions.
5. Measure cryptographic overhead and test rejection of invalid or malicious submissions.

## 2. Dataset and Experimental Setup

- Dataset: PathMNIST (MedMNIST)
- Image resolution in the reported experiments: 28 x 28
- Classification task: 9 classes
- Federated configuration: 5 clients
- Repeated experimental seeds: 42, 123, 2026
- Full official validation split: 10,004 images
- Official test split: 7,180 images

Different experiments use different training budgets, initialization procedures, and evaluation subsets. Results from different protocols must not be interpreted as controlled comparisons unless those settings are matched.

## 3. Model Performance

### Teacher Guidance and HQNN Development

| Configuration | Approx. full-validation accuracy |
|---|---:|
| Original HQNN reference | 48.84% |
| Distillation experiment after 10 FedAvg rounds | 52.96% |
| Supervised-warmup HQNN after 10 FedAvg rounds | 55.99% |

The teacher-guided experiments improved HQNN performance, but classical models remained stronger in the evaluated configurations.

The separate pretrained CNN teacher achieved approximately 71.37% full-validation accuracy. Classical direct and transform control models were evaluated separately and must not be confused with that teacher model.

Relevant results:

- `results/teacher_guidance/qnn_full_validation_results.csv`
- `results/teacher_guidance/qnn_distill_week4_history.csv`
- `results/teacher_guidance/qnn_distill_week4_summary.csv`
- `results/teacher_guidance/qnn_supervised_warmup_week4_history.csv`
- `results/baselines/qnn_classical_controls_history.csv`

### Single-Client vs Five-Client HQNN

At round 10 of the local-two-epoch experiment, the mean accuracy across seeds 42, 123, and 2026 was:

| Configuration | Mean round-10 validation accuracy |
|---|---:|
| Single-client, mapped initialization | 61.0% |
| Five-client, random initialization | 51.5% |
| Five-client, mapped initialization | 52.5% |

These round-history results use the experiment's configured validation subset, not the full official validation split.

Separately, the five-client mapped models achieved approximately 48.84% mean full-validation accuracy and 56.05% mean official-test accuracy across the same three seeds.

Relevant results:

- `results/federated/single_vs_five/`
- `results/federated/earlier_comparison/`
- `results/single_client/`
- `results/baselines/`

## 4. Security Architecture

The research framework includes:

- **CKKS:** approximate homomorphic encryption for weighted federated aggregation.
- **ML-DSA:** digital signatures for authenticated client submissions.
- **Submission validation:** checks performed before accepted updates are aggregated.
- **Lightweight trusted coordinator:** validates submissions and performs one encrypted weighted FedAvg operation per accepted round.

In the lightweight secure HQNN continuation, three seeds were evaluated across two rounds each. The recorded attack-testing results report 30 rejected attack attempts out of 30 and six accepted rounds executed with one encrypted aggregation each.

Plaintext and CKKS evaluation were compared to investigate numerical consistency.

### Security Boundaries

The lightweight coordinator is trusted to execute its prescribed code. The implementation is a single-process research demonstration and does not establish deployed cryptographic key isolation.

Valid signatures authenticate submissions; they do not independently prove that an untrusted server included every accepted update exactly once or used the correct aggregation weights.

The coordinator does not independently recompute encrypted aggregates to verify arbitrary server behavior.

ML-DSA is a post-quantum digital signature scheme. Its use does not imply that the CKKS encryption component is post-quantum secure.

The `dilithium-py` implementation is used for research prototyping, not production security.

## 5. Security Evaluation Results

The final lightweight experiment results are organized by seed:

- `results/lightweight/qnn_lightweight_seed42_history.csv`
- `results/lightweight/qnn_lightweight_seed42_attacks.csv`
- `results/lightweight/qnn_lightweight_seed123_history.csv`
- `results/lightweight/qnn_lightweight_seed123_attacks.csv`
- `results/lightweight/qnn_lightweight_seed2026_history.csv`
- `results/lightweight/qnn_lightweight_seed2026_attacks.csv`

The paired continuation experiments recorded approximately 60.00% mean validation accuracy on their configured 200-image validation subset.

This result is not directly comparable to accuracy measured on the full official validation split.

## 6. Repository Structure

~text
pq-medfl-guard/
├── README.md
├── config.py
├── main.py
├── main_ckks.py
├── main_secure.py
├── qnn_lightweight_secure_continuation.py
├── src/
│   ├── cnn/
│   ├── hqnn/
│   ├── federated/
│   └── security/
├── experiments/
│   ├── comparisons/
│   ├── evaluation/
│   ├── five_clients/
│   └── teacher_training/
├── notebooks/
│   ├── 01_HQNN_Results_Round_by_Round.ipynb
│   └── 02_HQNN_Cryptographic_Execution_Overhead.ipynb
├── results/
│   ├── baselines/
│   ├── single_client/
│   ├── federated/
│   ├── teacher_guidance/
│   └── lightweight/
├── docs/
│   └── HQNN_DEPENDENCIES.md
└── checkpoints/
~

Several original Python entry points remain at the repository root to preserve existing imports and experimental workflows. Some directories are organizational placeholders and may not yet contain tracked files.

Model checkpoints are maintained locally and are not included in the Git repository.

## 7. Analysis Notebooks

**Notebook 1: HQNN Results Round by Round**

`notebooks/01_HQNN_Results_Round_by_Round.ipynb`

Analyzes the final lightweight experiment histories and attack-testing outcomes.

**Notebook 2: HQNN Cryptographic Execution Overhead**

`notebooks/02_HQNN_Cryptographic_Execution_Overhead.ipynb`

Examines recorded execution times and cryptographic overhead.

Run these notebooks from the repository environment after installing the necessary scientific Python dependencies.

## 8. Running the Experiments

### Environment

Experiments were developed in Python and executed in a research computing environment.

Dependencies include PyTorch, quantum machine-learning components, MedMNIST, Pyfhel, and ML-DSA-related packages. Exact compatibility depends on the Python environment and system libraries.

On the UiS computing environment, the `pyfhel_build` Conda environment successfully loaded the dependencies needed for the organized experiment scripts.

### Original Federated Learning Modes

~bash
python main.py
python main_ckks.py
python main_secure.py
~

Additional security demonstrations:

~bash
PYTHONPATH="$PWD" python tests/test_mldsa.py
PYTHONPATH="$PWD" python tests/security_tests.py
python malicious_server_demo.py
~

The malicious-server demonstration explores server misbehavior; it should not be interpreted as proof that the full system prevents arbitrary malicious-server attacks.

### Compare Single-Client and Five-Client HQNNs

From the project root:

~bash
PYTHONPATH="$PWD" python \
  experiments/comparisons/compare_teacher_single_five_qnn.py --help
~

### Lightweight Secure HQNN Continuation

Inspect the experiment configuration:

~bash
PYTHONPATH="$PWD" python \
  qnn_lightweight_secure_continuation.py --help
~

An example invocation, requiring an existing local checkpoint, is:

~bash
PYTHONPATH="$PWD" python \
  qnn_lightweight_secure_continuation.py \
  --seed 42 \
  --initial-checkpoint qnn_supervised_warmup_week4_seed42_final.pt \
  --rounds 2 \
  --prefix qnn_lightweight_example_seed42
~

This launches an experiment; it is not a lightweight import test. The reported research results also depend on the original data sampling, training configuration, and initial checkpoints.

See `docs/HQNN_DEPENDENCIES.md` for the current HQNN Python dependency relationships.

## 9. Limitations and Future Work

- HQNN models did not outperform the stronger classical alternatives in the reported comparisons.
- Experiments were performed on 28 x 28 PathMNIST images.
- Evaluation budgets and subsets vary across experimental stages.
- The lightweight coordinator assumes trusted execution.
- Cryptographic authentication alone does not ensure correct server aggregation.
- Single-process experiments do not demonstrate distributed production deployment.
- Larger-resolution images, robustness under heterogeneous client data, stronger verifiable aggregation, and broader runtime profiling remain future research directions.

## 10. Research Status

This repository contains experimental results and research prototypes developed for a master's-level research project.

The work evaluates feasibility, accuracy, reproducibility, and limitations rather than claiming demonstrated quantum advantage or production-ready privacy guarantees.
