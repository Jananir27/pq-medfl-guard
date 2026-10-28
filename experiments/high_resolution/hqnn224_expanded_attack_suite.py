#!/usr/bin/env python3
"""Extended real-update security attacks against frozen ResidualHQNN-224.

Five PathMNIST-224 clients train for one round (200 images each, 2 local epochs).
Authenticates ML-DSA-signed CKKS submissions and checks four malicious
aggregates, plus metadata, ciphertext, signature, identity and replay attacks.

Security model: single-process prototype with separate aggregation-only object
and trusted CKKS verifier, NOT a distributed key-management implementation.
No existing checkpoints or histories are overwritten.
"""
import csv
import json
import random
import time
from pathlib import Path

import medmnist
import numpy as np
import torch
import torch.nn as nn
from medmnist import INFO
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from config import DATA_FLAG
from model_qnn import HybridQNN
from experiments.high_resolution.hqnn224_1000_validation import ResidualHQNN
from experiments.high_resolution.pq_pathmnist224_end_to_end_verification import (
    UntrustedAggregationRole, weighted_ckks_aggregate, verify_aggregate,
)
from src.security.ckks_utils import CKKSAggregator
from src.security.mldsa_utils import MLDSAClient
from src.security.submission import create_submission
from src.federated.model_utils import flatten_state_dict
from server import SecureAggregationServer

SEED = 42
OUT = Path('results/high_resolution/secure_hqnn224_attacks')
CSV_FILE = OUT / 'expanded_attack_results.csv'
SUMMARY_FILE = OUT / 'expanded_attack_summary.json'
if CSV_FILE.exists() or SUMMARY_FILE.exists():
    raise SystemExit('STOP: Attack-suite results already exist; no overwriting')
OUT.mkdir(parents=True, exist_ok=True)
if DATA_FLAG != 'pathmnist':
    raise SystemExit('STOP: Expected DATA_FLAG=pathmnist')

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)
started = time.perf_counter()

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])
cls = getattr(medmnist, INFO[DATA_FLAG]['python_class'])
dataset = cls(split='train', size=224, mmap_mode='r', download=True,
              transform=transform)
# Match the original 10-round plaintext and secure runs.
rng = np.random.default_rng(SEED)
indices = rng.choice(len(dataset), 1000, replace=False).tolist()
partitions = [p.tolist() for p in np.array_split(np.asarray(indices), 5)]
assert list(map(len, partitions)) == [200] * 5

def fresh_model():
    return ResidualHQNN(HybridQNN())

global_model = fresh_model()
base_state = {k: v.detach().cpu().clone()
              for k, v in global_model.state_dict().items()}
base_vector, _ = flatten_state_dict(base_state)
assert len(base_vector) == 5628

ckks = CKKSAggregator()
signers = {i: MLDSAClient(i) for i in range(1, 6)}
public_keys = {i: signers[i].public_key for i in signers}
aggregator = UntrustedAggregationRole()
assert not hasattr(aggregator, 'he')
assert not hasattr(aggregator, 'decrypt_vector')

criterion = nn.CrossEntropyLoss()
updates, submissions, train_seconds = [], [], 0.0
print('EXPANDED SECURE HQNN-224 ATTACK SUITE', flush=True)
print('Five real PathMNIST clients; 200 images/client; 2 local epochs', flush=True)
print('Frozen ResidualHQNN-224; 5628 parameters; ML-DSA + CKKS', flush=True)

for client_index, partition in enumerate(partitions):
    cid = client_index + 1
    local = fresh_model()  # No PennyLane deepcopy.
    local.load_state_dict(base_state)
    loader = DataLoader(
        Subset(dataset, partition), batch_size=8, shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(SEED + 1000 + client_index))
    optim = torch.optim.Adam(local.parameters(), lr=0.003)
    train_start = time.perf_counter()
    local.train()
    for _ in range(2):
        for x, y in loader:
            y = y.view(-1).long()
            optim.zero_grad()
            logits = local(x)
            loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            loss.backward()
            qgrad = local.hqnn.quantum.weights.grad
            if qgrad is None or not torch.isfinite(qgrad).all():
                raise RuntimeError('Missing or invalid quantum gradient')
            optim.step()
    elapsed = time.perf_counter() - train_start
    train_seconds += elapsed
    local_vector, _ = flatten_state_dict(local.state_dict())
    delta = local_vector - base_vector
    updates.append(delta)
    ciphertexts = ckks.encrypt_vector(delta)
    submissions.append(create_submission(
        client_id=cid, round_number=1, model_version=0,
        number_of_samples=200, encrypted_chunks=ciphertexts,
        signer=signers[cid]))
    print(f'Client {cid}: trained {elapsed:.2f}s; signed encrypted update', flush=True)

records = []
def record(category, name, expected_accept, observed_accept, reason, duration, deviation=None):
    passed = expected_accept == bool(observed_accept)
    row = {
        'category': category, 'attack': name,
        'expected_accept': expected_accept,
        'observed_accept': bool(observed_accept),
        'test_pass': passed, 'reason': str(reason),
        'seconds': round(float(duration), 6),
        'max_abs_deviation': ('' if deviation is None else float(deviation)),
    }
    records.append(row)
    print(f'{"PASS" if passed else "FAIL"} | {category:13s} | {name:31s} | '
          f'accepted={observed_accept} | {reason}', flush=True)

# A fresh verifier instance per mutation avoids a prior accepted submission
# accidentally masking a missing integrity check as "duplicate".
def check_submission(name, mutated, expect_accept=False, round_expected=1,
                     version_expected=0):
    backend = SecureAggregationServer(public_keys)
    start = time.perf_counter()
    try:
        accepted, reason, _ = backend.verify_submission(
            mutated, expected_round=round_expected,
            expected_model_version=version_expected)
    except Exception as exc:
        accepted, reason = False, f'Parser exception rejected: {type(exc).__name__}: {exc}'
    record('submission', name, expect_accept, accepted, reason,
           time.perf_counter() - start)

# Legitimate submissions, replay on the same verifying server.
backend = SecureAggregationServer(public_keys)
for sub in submissions:
    start = time.perf_counter()
    accepted, reason, _ = backend.verify_submission(
        sub, expected_round=1, expected_model_version=0)
    record('submission', f'honest_client_{sub["client_id"]}', True,
           accepted, reason, time.perf_counter() - start)
start = time.perf_counter()
accepted, reason, _ = backend.verify_submission(
    submissions[0], expected_round=1, expected_model_version=0)
record('submission', 'duplicate_replay', False, accepted,
       reason, time.perf_counter()-start)

original = submissions[0]
def changed(**fields):
    return {**original, **fields}

check_submission('wrong_round', changed(round_number=2))
check_submission('stale_model_version', changed(model_version=9))
check_submission('altered_sample_count', changed(number_of_samples=1000))
check_submission('unknown_client', changed(client_id=999))
check_submission('client_impersonation', changed(client_id=2))

sig = bytearray(original['signature'])
sig[0] ^= 1
check_submission('modified_signature', changed(signature=bytes(sig)))
wrong_key_sig, _ = signers[2].sign(original['signed_message'])
check_submission('other_client_signing_key',
                 changed(signature=wrong_key_sig))

modified_bytes = list(original['serialized_chunks'])
first = bytearray(modified_bytes[0])
first[0] ^= 1
modified_bytes[0] = bytes(first)
check_submission('modified_serialized_ciphertext',
                 changed(serialized_chunks=modified_bytes))

# Critical binding check: altered encrypted_chunks object but ORIGINAL signed
# serialized bytes. A verifier MUST reject this, otherwise a caller can pass
# mismatched live ciphertext objects that never passed the signature check.
check_submission('changed_live_ciphertext_object',
                 changed(encrypted_chunks=submissions[1]['encrypted_chunks']))

# All aggregate comparisons use the immutable submissions originally accepted
# by backend, against an independently recomputed 5-client expected aggregate.
chunks = [s['encrypted_chunks'] for s in submissions]
counts = [s['number_of_samples'] for s in submissions]
expected = weighted_ckks_aggregate(chunks, counts)
client_weights = np.asarray(counts, dtype=np.float64)
assert counts == [200] * 5

candidates = {
    'honest': aggregator.aggregate(chunks, counts),
    'client_omission': aggregator.aggregate(chunks[:-1], counts[:-1]),
    'client_duplication': aggregator.aggregate(chunks + [chunks[0]],
                                               counts + [counts[0]]),
    'incorrect_weights': aggregator.aggregate(chunks,
                                [50000, 12500, 12500, 12500, 12500]),
    'stale_zero_aggregate': ckks.encrypt_vector(np.zeros(len(base_vector))),
}
for name, response in candidates.items():
    start = time.perf_counter()
    decision = verify_aggregate(ckks, response, expected, len(base_vector))
    record('aggregation', name, name == 'honest', decision['accepted'],
           'independent CKKS recomputation', time.perf_counter()-start,
           deviation=decision['max_abs_error'])

plain_delta = np.average(np.stack(updates), axis=0, weights=counts)
secure_delta = ckks.decrypt_vector(expected, len(base_vector))
ckks_error = float(np.max(np.abs(plain_delta-secure_delta)))
if not np.isfinite(ckks_error) or ckks_error >= 1e-4:
    raise RuntimeError(f'CKKS decrypted aggregate mismatch: {ckks_error}')

with CSV_FILE.open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)

summary = {
    'architecture': 'Frozen ResidualHQNN-224',
    'model_parameters': len(base_vector),
    'real_training_images': 1000,
    'clients': 5,
    'local_epochs': 2,
    'attack_cases': len(records),
    'passed_cases': sum(r['test_pass'] for r in records),
    'failed_cases': [r['attack'] for r in records if not r['test_pass']],
    'ckks_max_absolute_difference': ckks_error,
    'client_training_seconds': train_seconds,
    'wall_seconds': time.perf_counter()-started,
    'limitation': ('Single-process key-owning verifier; this suite does not '
                   'establish real-network security, privacy, or threshold CKKS.'),
}
SUMMARY_FILE.write_text(json.dumps(summary, indent=2))
print('\nATTACK SUITE SUMMARY')
for key, value in summary.items():
    print(f'{key}: {value}')
print(f'CSV: {CSV_FILE}\nJSON: {SUMMARY_FILE}', flush=True)
if summary['failed_cases']:
    raise SystemExit('FAIL: Security attack cases need review. DO NOT claim all attacks rejected.')
print('ALL EXPANDED HQNN-224 ATTACK TESTS PASSED', flush=True)

