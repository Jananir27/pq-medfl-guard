# Residual HQNN-224: federated learning and security evaluation

**Supervisor progress brief — 28 October 2026**

## Experimental configuration

- Frozen architecture: 224×224 PathMNIST → residual preprocessing → original 4-qubit HQNN → 9 classes.
- Trainable parameters: 5,628; clients: 5; 1,000 training images (200/client); 200 official validation images.
- Training schedule: 10 FedAvg rounds × 2 local epochs per client; single-machine CPU simulation.
- Cryptographic integration: CKKS approximate encrypted updates and ML-DSA authenticated submissions.

## Measured results

| Metric | Standalone plaintext FL | Paired plaintext / secure FL |
|---|---:|---:|
| Final validation accuracy | 41.00% | 41.50% / 41.50% |
| Final validation macro-F1 | 0.2645 | 0.2659 / 0.2659 |
| Best secure-run macro-F1 | — | 0.2876 (round 6) |
| Maximum absolute CKKS aggregate error | — | 1.041e-08 |
| Client training time, ten rounds | — | 167.69 s |
| Measured cryptographic/verification operations | — | 7.93 s |
| Elapsed experiment time | 315.50 s (external real) | 330.40 s (internal wall) |
| Encrypted submissions + signatures | — | 39,492,700 bytes (39.49 MB) |

**Interpretation:** The paired plaintext and CKKS aggregators used identical actual client updates per round. All ten paired validation accuracy and macro-F1 values matched, so within the tested configuration CKKS approximation did not change classification results. The stand-alone baseline followed a separate training trajectory: differences between 41.0% and 41.5% are **not** an encryption benefit.

## Expanded attack verification

- Status: **PASS** — 20/20 expected decisions matched.
- Tested ML-DSA submission authentication, replay, round/version/client/sample metadata, signed bytes, signature substitution, and live-ciphertext-to-signed-bytes binding.
- Tested ciphertext aggregation integrity: honest inclusion, client omission, duplication, wrong weights, and stale/zero aggregate, using independent CKKS recomputation.
- Attack-suite maximum plaintext–CKKS difference: 7.646e-09.

## Limitations and next decisions

- The trusted verifier and encryption-key owner are simulated in one process; this is not threshold CKKS or an independently deployed multi-party protocol.
- ML-DSA authenticates the bound client messages; it does not by itself prove FedAvg correctness. Independent recomputation checks the *tested* aggregator deviations within numerical tolerance.
- CKKS has approximate arithmetic. Cryptographic security strength and post-quantum claims depend on parameter selection and an explicit threat model, which require separate review.
- Process-level runtime comparisons are indicative only: the standalone plaintext timing is external elapsed time, whereas the paired secure timing is internal wall time and includes extra evaluation.
- Five-seed centralized architecture testing is complete, but the federated/security comparison is a single-seed baseline; repeated secure-FL seeds and non-IID partitions remain future work.

## Proposed supervisor discussion

Given that the frozen Residual HQNN-224 has passed federated and paired CKKS/ML-DSA integration, should the next contribution prioritize non-IID federated evaluation, a formal malicious-server threat model and trust separation, or a classical baseline under the same secure training schedule?

---
Evidence: local plaintext and secure history CSVs, secure summary JSON, and expanded attack-suite CSV/JSON.
