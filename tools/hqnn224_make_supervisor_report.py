#!/usr/bin/env python3
"""Generate an evidence-based HQNN-224 security comparison markdown report.
Run from ~/medical_fl after the expanded attack suite, without rerunning FL.
"""
import csv
import json
from pathlib import Path
from statistics import mean

PLAIN_DIR = Path('results/high_resolution/federated_1000_fixed')
SECURE_DIR = Path('results/high_resolution/secure_hqnn224_10rounds')
ATTACK_DIR = Path('results/high_resolution/secure_hqnn224_attacks')
REPORT = ATTACK_DIR / 'HQNN224_security_comparison_supervisor.md'

if REPORT.exists():
    raise SystemExit(f'STOP: Existing report not overwritten: {REPORT}')

def rows(path):
    if not path.exists():
        raise SystemExit(f'STOP: Required file missing: {path}')
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))

plain = rows(PLAIN_DIR / 'plaintext_history.csv')
secure = rows(SECURE_DIR / 'history.csv')
attack_results = rows(ATTACK_DIR / 'expanded_attack_results.csv')
summary = json.loads((SECURE_DIR / 'summary.json').read_text())
attacks = json.loads((ATTACK_DIR / 'expanded_attack_summary.json').read_text())
if len(plain) != 10 or len(secure) != 10:
    raise SystemExit('STOP: Expected exactly 10 rounds in each history')
if len(attack_results) != attacks['attack_cases']:
    raise SystemExit('STOP: Attack results count mismatch')

same_accuracy_each_round = all(
    abs(float(r['plain_accuracy'])-float(r['secure_accuracy'])) < 1e-10 and
    abs(float(r['plain_macro_f1'])-float(r['secure_macro_f1'])) < 1e-10
    for r in secure
)
if not same_accuracy_each_round:
    raise SystemExit('STOP: Paired plaintext and CKKS trajectories differ; inspect results')

plaintext_real = None
timing = PLAIN_DIR / 'total_timing.txt'
if timing.exists():
    for line in timing.read_text().splitlines():
        if line.startswith('real '):
            plaintext_real = float(line.split()[1])
            break

plain_final = plain[-1]
sec_final = secure[-1]
sec_best = max(secure, key=lambda x: float(x['secure_macro_f1']))
sub_bytes = int(summary['total_submission_bytes'])
pass_count = sum(row['test_pass'].strip().lower() == 'true' for row in attack_results)
security_status = ('PASS' if pass_count == len(attack_results) else 'INCOMPLETE / REVIEW FAILURES')

lines = [
    '# Residual HQNN-224: federated learning and security evaluation',
    '',
    '**Supervisor progress brief — 28 October 2026**',
    '',
    '## Experimental configuration',
    '',
    '- Frozen architecture: 224×224 PathMNIST → residual preprocessing → original 4-qubit HQNN → 9 classes.',
    '- Trainable parameters: 5,628; clients: 5; 1,000 training images (200/client); 200 official validation images.',
    '- Training schedule: 10 FedAvg rounds × 2 local epochs per client; single-machine CPU simulation.',
    '- Cryptographic integration: CKKS approximate encrypted updates and ML-DSA authenticated submissions.',
    '',
    '## Measured results',
    '',
    '| Metric | Standalone plaintext FL | Paired plaintext / secure FL |',
    '|---|---:|---:|',
    f'| Final validation accuracy | {100*float(plain_final["val_accuracy"]):.2f}% | {100*float(sec_final["plain_accuracy"]):.2f}% / {100*float(sec_final["secure_accuracy"]):.2f}% |',
    f'| Final validation macro-F1 | {float(plain_final["val_macro_f1"]):.4f} | {float(sec_final["plain_macro_f1"]):.4f} / {float(sec_final["secure_macro_f1"]):.4f} |',
    f'| Best secure-run macro-F1 | — | {float(sec_best["secure_macro_f1"]):.4f} (round {sec_best["round"]}) |',
    f'| Maximum absolute CKKS aggregate error | — | {float(summary["max_ckks_error_all_rounds"]):.3e} |',
    f'| Client training time, ten rounds | — | {float(summary["total_client_training_seconds"]):.2f} s |',
    f'| Measured cryptographic/verification operations | — | {float(summary["total_cryptography_seconds"]):.2f} s |',
    f'| Elapsed experiment time | {f"{plaintext_real:.2f} s (external real)" if plaintext_real is not None else "Not available"} | {float(summary["total_wall_seconds"]):.2f} s (internal wall) |',
    f'| Encrypted submissions + signatures | — | {sub_bytes:,} bytes ({sub_bytes/1_000_000:.2f} MB) |',
    '',
    '**Interpretation:** The paired plaintext and CKKS aggregators used identical actual client updates per round. '
    'All ten paired validation accuracy and macro-F1 values matched, so within the tested configuration '
    'CKKS approximation did not change classification results. The stand-alone baseline followed a separate '
    'training trajectory: differences between 41.0% and 41.5% are **not** an encryption benefit.',
    '',
    '## Expanded attack verification',
    '',
    f'- Status: **{security_status}** — {pass_count}/{len(attack_results)} expected decisions matched.',
    '- Tested ML-DSA submission authentication, replay, round/version/client/sample metadata, signed bytes, '
    'signature substitution, and live-ciphertext-to-signed-bytes binding.',
    '- Tested ciphertext aggregation integrity: honest inclusion, client omission, duplication, wrong weights, '
    'and stale/zero aggregate, using independent CKKS recomputation.',
    f'- Attack-suite maximum plaintext–CKKS difference: {float(attacks["ckks_max_absolute_difference"]):.3e}.',
]
if attacks['failed_cases']:
    lines += ['- **Failed/unsafe cases:** ' + ', '.join(attacks['failed_cases']) + '. Do not claim they are mitigated.']
lines += [
    '',
    '## Limitations and next decisions',
    '',
    '- The trusted verifier and encryption-key owner are simulated in one process; this is not threshold CKKS '
    'or an independently deployed multi-party protocol.',
    '- ML-DSA authenticates the bound client messages; it does not by itself prove FedAvg correctness. '
    'Independent recomputation checks the *tested* aggregator deviations within numerical tolerance.',
    '- CKKS has approximate arithmetic. Cryptographic security strength and post-quantum claims depend on '
    'parameter selection and an explicit threat model, which require separate review.',
    '- Process-level runtime comparisons are indicative only: the standalone plaintext timing is external '
    'elapsed time, whereas the paired secure timing is internal wall time and includes extra evaluation.',
    '- Five-seed centralized architecture testing is complete, but the federated/security comparison is '
    'a single-seed baseline; repeated secure-FL seeds and non-IID partitions remain future work.',
    '',
    '## Proposed supervisor discussion',
    '',
    'Given that the frozen Residual HQNN-224 has passed federated and paired CKKS/ML-DSA integration, '
    'should the next contribution prioritize non-IID federated evaluation, a formal malicious-server threat '
    'model and trust separation, or a classical baseline under the same secure training schedule?',
    '',
    '---',
    'Evidence: local plaintext and secure history CSVs, secure summary JSON, and expanded attack-suite CSV/JSON.',
]
REPORT.parent.mkdir(parents=True, exist_ok=True)
REPORT.write_text('\n'.join(lines)+'\n')
print(f'REPORT CREATED: {REPORT}')
print(f'Attack checks: {pass_count}/{len(attack_results)}; status {security_status}')
print(f'Plaintext/CKKS paired validation paths identical in all rounds: {same_accuracy_each_round}')

