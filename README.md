# pq-medfl-guard

Experimental framework for five-client medical federated learning with
CKKS-encrypted aggregation and ML-DSA authenticated client submissions.

## Implemented modes

- `python main.py`: plaintext five-client FedAvg baseline.
- `python main_ckks.py`: CKKS encrypted FedAvg baseline.
- `python main_secure.py`: CKKS + ML-DSA, dropout and structured metrics.
- `python security_tests.py`: valid, duplicate, replay, ciphertext-tampering,
  metadata-tampering and wrong-key tests.
- `python malicious_server_demo.py`: omission, duplication, wrong-weight and
  stale-aggregate demonstrations.
- `python plot_results.py`: comparison graph from generated CSV files.

## Experiment settings

Edit `config.py` to choose `DATA_PARTITION` (`iid` or `dirichlet`),
`DIRICHLET_ALPHA`, `PARTICIPATION_RATE`, and `NUM_ROUNDS`.

The clients encrypt unweighted model updates. The server verifies each ML-DSA
signature, calculates FedAvg weights from accepted sample counts, and performs
scalar multiplication and addition over CKKS ciphertexts. Only the aggregate
is decrypted.

## Suggested run order

```bash
python test_mldsa.py
python security_tests.py
python malicious_server_demo.py
python main.py
python main_ckks.py
python main_secure.py
python plot_results.py
```

ML-DSA authenticates client submissions but does not prove that the server
used every accepted update exactly once or applied the correct weights. That
malicious-server verification problem remains future research. `dilithium-py`
is suitable for prototyping and education, not production deployment.

