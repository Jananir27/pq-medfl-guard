"""Ten-round paired plaintext/CKKS FedAvg using fixed ResidualHQNN-224.
Uses the exact local client updates for plaintext and CKKS aggregation each round.
The secure aggregate is the global model for the next round.
"""
import csv
import os
import json
import random
import time
from pathlib import Path

import medmnist
import numpy as np
import torch
import torch.nn as nn
from medmnist import INFO
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from config import DATA_FLAG
from experiments.high_resolution.hqnn224_native_pooled import HQNN224NativePooled
from experiments.high_resolution.pq_pathmnist224_end_to_end_verification import (
    UntrustedAggregationRole, weighted_ckks_aggregate, verify_aggregate,
)
from src.security.ckks_utils import CKKSAggregator
from src.security.mldsa_utils import MLDSAClient
from src.security.submission import create_submission
from src.federated.model_utils import flatten_state_dict
from server import SecureAggregationServer

SEED = int(os.environ.get("HQNN_SEED", "42"))
CLIENTS = 5
ROUNDS = int(os.environ.get("HQNN_ROUNDS", "10"))
LOCAL_EPOCHS = 2
TRAIN_SIZE = 1000
VAL_SIZE = 200
OUT = Path(f"results/high_resolution/native224_secure_fedavg/seed{SEED}_rounds{ROUNDS}")
CKPT = Path(f"checkpoints/high_resolution/native224_secure_fedavg/seed{SEED}_rounds{ROUNDS}")
HISTORY = OUT / 'history.csv'
SUMMARY = OUT / 'summary.json'
BEST = CKPT / 'secure_best.pt'

if OUT.exists() or CKPT.exists():
    raise SystemExit('STOP: Existing 10-round secure output found. No overwriting.')
OUT.mkdir(parents=True, exist_ok=True)
CKPT.mkdir(parents=True, exist_ok=True)
if DATA_FLAG != 'pathmnist':
    raise SystemExit('This experiment requires DATA_FLAG=pathmnist')

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)
total_start = time.perf_counter()

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])
cls = getattr(medmnist, INFO[DATA_FLAG]['python_class'])
kwargs = dict(size=224, mmap_mode='r', download=True, transform=transform)
train_dataset = cls(split='train', **kwargs)
val_dataset = cls(split='val', **kwargs)
rng = np.random.default_rng(42)
train_indices = rng.choice(len(train_dataset), TRAIN_SIZE, replace=False).tolist()
val_indices = rng.choice(len(val_dataset), VAL_SIZE, replace=False).tolist()
partitions = [p.tolist() for p in np.array_split(np.asarray(train_indices), CLIENTS)]
counts = [len(p) for p in partitions]
assert counts == [200] * 5

val_loader = DataLoader(Subset(val_dataset, val_indices), batch_size=16,
                        shuffle=False, num_workers=0)

def create_model():
    return HQNN224NativePooled()


def evaluate(model):
    model.eval()
    preds, actual = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            preds.extend(model(images).argmax(1).tolist())
            actual.extend(labels.view(-1).long().tolist())
    return (float(np.mean(np.asarray(preds) == np.asarray(actual))),
            float(f1_score(actual, preds, labels=list(range(9)),
                           average='macro', zero_division=0)))


def state_from_delta(base, delta):
    result = {}
    start = 0
    for key, old in base.items():
        if not torch.is_floating_point(old):
            raise RuntimeError(f'Unsupported state tensor: {key}')
        count = old.numel()
        chunk = np.asarray(delta[start:start+count])
        if len(chunk) != count:
            raise RuntimeError('Incomplete flattened model vector')
        result[key] = old + torch.as_tensor(chunk.copy(), dtype=old.dtype).reshape(old.shape)
        start += count
    if start != len(delta):
        raise RuntimeError('Extra data in flattened model vector')
    return result


def state_copy(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


global_model = create_model()
number_parameters = sum(p.numel() for p in global_model.parameters() if p.requires_grad)
assert number_parameters == 4601
base_vector, _ = flatten_state_dict(global_model.state_dict())
assert len(base_vector) == 4601

setup_start = time.perf_counter()
ckks = CKKSAggregator()
signers = {cid: MLDSAClient(cid) for cid in range(1, CLIENTS+1)}
authenticator = SecureAggregationServer({cid: signer.public_key
                                         for cid, signer in signers.items()})
aggregator = UntrustedAggregationRole()
assert not hasattr(aggregator, 'he') and not hasattr(aggregator, 'decrypt_vector')
setup_seconds = time.perf_counter() - setup_start

criterion = nn.CrossEntropyLoss()
fields = [
    'round', 'plain_accuracy', 'secure_accuracy', 'plain_macro_f1', 'secure_macro_f1',
    'max_ckks_delta_error', 'client_train_seconds', 'plain_aggregate_seconds',
    'encrypt_seconds', 'sign_seconds', 'verify_signature_seconds',
    'encrypted_aggregate_seconds', 'recompute_seconds', 'aggregate_verify_seconds',
    'decrypt_seconds', 'validation_seconds', 'round_seconds', 'ciphertext_signature_bytes',
    'omission_rejected',
]
history = []
best_f1 = -1.0
print('SECURE NATIVE HQNN-224 — PAIRED FedAvg')
print(f'Clients {CLIENTS}; samples per client {counts}; rounds {ROUNDS}; local epochs {LOCAL_EPOCHS}')
print(f'Parameters: {number_parameters}; secure setup {setup_seconds:.3f}s; CPU')
print('Paired plaintext and CKKS aggregation on identical updates', flush=True)

for rnd in range(1, ROUNDS+1):
    round_start = time.perf_counter()
    base_state = state_copy(global_model)
    global_vec, spec = flatten_state_dict(base_state)
    updates, cipher_updates, accepted_counts = [], [], []
    train_s = encrypt_s = sign_s = signature_verify_s = 0.0
    transmitted_bytes = 0

    for client_index, indices in enumerate(partitions):
        cid = client_index + 1
        # Fresh PennyLane simulator object; deepcopy fails after simulation.
        local = create_model()
        local.load_state_dict(base_state)
        loader = DataLoader(Subset(train_dataset, indices), batch_size=8,
                            shuffle=True, num_workers=0,
                            generator=torch.Generator().manual_seed(
                                SEED + 1000 * rnd + client_index))
        optimizer = torch.optim.Adam(local.parameters(), lr=0.003)
        local.train()
        start = time.perf_counter()
        for _ in range(LOCAL_EPOCHS):
            for images, labels in loader:
                labels = labels.view(-1).long()
                optimizer.zero_grad()
                logits = local(images)
                loss = criterion(logits, labels)
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Nonfinite loss, round {rnd}, client {cid}')
                loss.backward()
                qgrad = local.quantum.weights.grad
                if qgrad is None or not torch.isfinite(qgrad).all():
                    raise RuntimeError(f'Invalid quantum gradient, round {rnd}, client {cid}')
                optimizer.step()
        train_s += time.perf_counter() - start

        local_vec, local_spec = flatten_state_dict(local.state_dict())
        if len(local_vec) != len(global_vec):
            raise RuntimeError('Model vector size mismatch')
        delta = local_vec - global_vec
        updates.append(delta)

        start = time.perf_counter()
        encrypted = ckks.encrypt_vector(delta)
        encrypt_s += time.perf_counter() - start
        submission = create_submission(
            client_id=cid, round_number=rnd, model_version=rnd-1,
            number_of_samples=len(indices), encrypted_chunks=encrypted,
            signer=signers[cid],
        )
        sign_s += submission['signing_time']
        ok, reason, elapsed = authenticator.verify_submission(
            submission, expected_round=rnd, expected_model_version=rnd-1)
        signature_verify_s += elapsed
        if not ok:
            raise RuntimeError(f'Client {cid} rejected in round {rnd}: {reason}')
        cipher_updates.append(submission['encrypted_chunks'])
        accepted_counts.append(submission['number_of_samples'])
        transmitted_bytes += (sum(map(len, submission['serialized_chunks']))
                              + len(submission['signature']))

    start = time.perf_counter()
    plain_delta = np.average(np.stack(updates), axis=0, weights=counts)
    plain_aggregate_s = time.perf_counter() - start

    start = time.perf_counter()
    secure_chunks = aggregator.aggregate(cipher_updates, accepted_counts)
    encrypted_aggregate_s = time.perf_counter() - start

    start = time.perf_counter()
    expected_chunks = weighted_ckks_aggregate(cipher_updates, accepted_counts)
    recompute_s = time.perf_counter() - start

    start = time.perf_counter()
    honest = verify_aggregate(ckks, secure_chunks, expected_chunks, len(global_vec))
    omission = aggregator.aggregate(cipher_updates[:-1], accepted_counts[:-1])
    malicious = verify_aggregate(ckks, omission, expected_chunks, len(global_vec))
    aggregate_verify_s = time.perf_counter() - start
    if not honest['accepted'] or malicious['accepted']:
        raise RuntimeError(f'Aggregate verification failed in round {rnd}')

    start = time.perf_counter()
    secure_delta = ckks.decrypt_vector(secure_chunks, len(global_vec))
    decrypt_s = time.perf_counter() - start
    error = float(np.max(np.abs(plain_delta-secure_delta)))
    if not np.isfinite(error) or error > 1e-4:
        raise RuntimeError(f'Excessive CKKS error at round {rnd}: {error}')

    # Same base and client updates, only aggregation method differs.
    plain_model = create_model()
    plain_model.load_state_dict(state_from_delta(base_state, plain_delta))
    global_model.load_state_dict(state_from_delta(base_state, secure_delta))
    start = time.perf_counter()
    plain_acc, plain_f1 = evaluate(plain_model)
    secure_acc, secure_f1 = evaluate(global_model)
    validation_s = time.perf_counter() - start

    row = dict(
        round=rnd, plain_accuracy=plain_acc, secure_accuracy=secure_acc,
        plain_macro_f1=plain_f1, secure_macro_f1=secure_f1,
        max_ckks_delta_error=error, client_train_seconds=train_s,
        plain_aggregate_seconds=plain_aggregate_s, encrypt_seconds=encrypt_s,
        sign_seconds=sign_s, verify_signature_seconds=signature_verify_s,
        encrypted_aggregate_seconds=encrypted_aggregate_s,
        recompute_seconds=recompute_s, aggregate_verify_seconds=aggregate_verify_s,
        decrypt_seconds=decrypt_s, validation_seconds=validation_s,
        round_seconds=time.perf_counter() - round_start,
        ciphertext_signature_bytes=transmitted_bytes,
        omission_rejected=True,
    )
    history.append(row)
    with HISTORY.open('w', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)

    if secure_f1 > best_f1:
        best_f1 = secure_f1
        torch.save(dict(round=rnd, model_state=state_copy(global_model),
                        client_indices=partitions, val_indices=val_indices,
                        val_accuracy=secure_acc, val_macro_f1=secure_f1,
                        seed=SEED, security='CKKS + ML-DSA'), BEST)
    print(f'ROUND {rnd:2d}/{ROUNDS} | Plain {plain_acc*100:.2f}% F1 {plain_f1:.4f}'
          f' | Secure {secure_acc*100:.2f}% F1 {secure_f1:.4f}'
          f' | CKKS error {error:.2e} | Train {train_s:.2f}s'
          f' | Encrypt {encrypt_s:.3f}s | Sign {sign_s:.3f}s'
          f' | Verify {signature_verify_s:.3f}s'
          f' | Round {row["round_seconds"]:.2f}s', flush=True)

summary = {
    'rounds': ROUNDS, 'clients': CLIENTS, 'model': 'HQNN224NativePooled',
    'train_images': TRAIN_SIZE, 'validation_images': VAL_SIZE,
    'final_plain_accuracy': history[-1]['plain_accuracy'],
    'final_secure_accuracy': history[-1]['secure_accuracy'],
    'final_plain_macro_f1': history[-1]['plain_macro_f1'],
    'final_secure_macro_f1': history[-1]['secure_macro_f1'],
    'best_secure_macro_f1': best_f1,
    'max_ckks_error_all_rounds': max(r['max_ckks_delta_error'] for r in history),
    'key_setup_seconds': setup_seconds,
    'total_client_training_seconds': sum(r['client_train_seconds'] for r in history),
    'total_cryptography_seconds': sum(
        r[k] for r in history for k in ('encrypt_seconds', 'sign_seconds',
                                        'verify_signature_seconds',
                                        'encrypted_aggregate_seconds',
                                        'recompute_seconds',
                                        'aggregate_verify_seconds',
                                        'decrypt_seconds')),
    'total_submission_bytes': sum(r['ciphertext_signature_bytes'] for r in history),
    'total_wall_seconds': time.perf_counter()-total_start,
    'all_omission_checks_rejected': all(r['omission_rejected'] for r in history),
}
SUMMARY.write_text(json.dumps(summary, indent=2))
print('\nSECURE NATIVE HQNN SUMMARY')
for k, v in summary.items():
    print(f'{k}: {v}')
print(f'History: {HISTORY}\nBest checkpoint: {BEST}\nSummary: {SUMMARY}')
print('ALL SECURE ROUNDS COMPLETED', flush=True)

