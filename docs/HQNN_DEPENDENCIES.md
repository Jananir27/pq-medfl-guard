# HQNN Source Dependency Report

Entry point: `qnn_lightweight_secure_continuation.py`

## Required local Python files

- `ckks_utils.py`
- `client.py`
- `client_qnn.py`
- `compare_classical_qnn_multiseed.py`
- `config.py`
- `dataset.py`
- `experiment_utils.py`
- `federated_qnn_teacher_guided.py`
- `mldsa_utils.py`
- `model.py`
- `model_qnn.py`
- `model_utils.py`
- `pq_secure_coordinator_pathmnist_demo.py`
- `qnn_ckks_mldsa_attack_test_fixed.py`
- `qnn_lightweight_secure_continuation.py`
- `qnn_teacher_guided_ckks_mldsa_secure.py`
- `server.py`
- `submission.py`

## Import relationships

- `ckks_utils.py` → `config.py`
- `client.py` → `config.py`
- `compare_classical_qnn_multiseed.py` → `config.py`
- `compare_classical_qnn_multiseed.py` → `model_qnn.py`
- `dataset.py` → `config.py`
- `federated_qnn_teacher_guided.py` → `client_qnn.py`
- `federated_qnn_teacher_guided.py` → `compare_classical_qnn_multiseed.py`
- `federated_qnn_teacher_guided.py` → `model_qnn.py`
- `federated_qnn_teacher_guided.py` → `server.py`
- `model.py` → `config.py`
- `pq_secure_coordinator_pathmnist_demo.py` → `ckks_utils.py`
- `pq_secure_coordinator_pathmnist_demo.py` → `client.py`
- `pq_secure_coordinator_pathmnist_demo.py` → `config.py`
- `pq_secure_coordinator_pathmnist_demo.py` → `dataset.py`
- `pq_secure_coordinator_pathmnist_demo.py` → `experiment_utils.py`
- `pq_secure_coordinator_pathmnist_demo.py` → `mldsa_utils.py`
- `pq_secure_coordinator_pathmnist_demo.py` → `model.py`
- `pq_secure_coordinator_pathmnist_demo.py` → `model_utils.py`
- `pq_secure_coordinator_pathmnist_demo.py` → `submission.py`
- `qnn_ckks_mldsa_attack_test_fixed.py` → `config.py`
- `qnn_ckks_mldsa_attack_test_fixed.py` → `model_qnn.py`
- `qnn_ckks_mldsa_attack_test_fixed.py` → `model_utils.py`
- `qnn_lightweight_secure_continuation.py` → `client_qnn.py`
- `qnn_lightweight_secure_continuation.py` → `compare_classical_qnn_multiseed.py`
- `qnn_lightweight_secure_continuation.py` → `config.py`
- `qnn_lightweight_secure_continuation.py` → `federated_qnn_teacher_guided.py`
- `qnn_lightweight_secure_continuation.py` → `mldsa_utils.py`
- `qnn_lightweight_secure_continuation.py` → `pq_secure_coordinator_pathmnist_demo.py`
- `qnn_lightweight_secure_continuation.py` → `qnn_ckks_mldsa_attack_test_fixed.py`
- `qnn_lightweight_secure_continuation.py` → `qnn_teacher_guided_ckks_mldsa_secure.py`
- `qnn_lightweight_secure_continuation.py` → `submission.py`
- `qnn_teacher_guided_ckks_mldsa_secure.py` → `client_qnn.py`
- `qnn_teacher_guided_ckks_mldsa_secure.py` → `compare_classical_qnn_multiseed.py`
- `qnn_teacher_guided_ckks_mldsa_secure.py` → `config.py`
- `qnn_teacher_guided_ckks_mldsa_secure.py` → `federated_qnn_teacher_guided.py`
- `qnn_teacher_guided_ckks_mldsa_secure.py` → `qnn_ckks_mldsa_attack_test_fixed.py`
- `server.py` → `mldsa_utils.py`
- `server.py` → `submission.py`
