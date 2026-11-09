#!/usr/bin/env python3
"""HQNN-224 Dirichlet non-IID + CKKS + ML-DSA + simulated lightweight coordinator.

Design deliberately matches experiments/high_resolution/hqnn224_noniid_fedavg_earlystop.py:
  - original native 224x224 PathMNIST, selected 1,000 train + 200 val samples;
  - the EXACT original saved per-alpha, per-seed client partition.json;
  - five clients, Adam 0.003, batch 8, two local epochs;
  - client-count-weighted FedAvg; secure delta drives the next global round;
  - separate best-observed-F1 checkpoint from patience-anchor threshold;
  - cap=300 rounds, min=50, patience=40, min_delta=0.001.

Security model: Local, single-process simulation. The coordinator possesses ML-DSA
public keys and ciphertexts but NO CKKS secret/decryption key. A distinct trusted
verifier holds CKKS decryption keys and independently checks aggregate correctness.
This is NOT a separately deployed/networked/threshold-secure protocol.

Safety: Never overwrites existing experiment paths, never writes secret keys to disk,
never reads the official TEST split, never touches original plaintext results.
"""

import argparse
import csv
import json
import math
import random
import re
import time
from pathlib import Path

import medmnist
import numpy as np
import torch
import torch.nn as nn
from medmnist import INFO
from sklearn.metrics import accuracy_score, f1_score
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

ALPHAS = (0.1, 0.5, 1.0, 10.0, 100.0)
SEEDS = (42, 43, 44, 45, 46)
CLIENTS = 5
CLASSES = 9
TRAIN_SIZE = 1000
VAL_SIZE = 200
DATA_SEED = 42
PLAIN_ROOT = Path('results/high_resolution/native224_dirichlet_fedavg')
SECURE_ROOT = Path('results/high_resolution/native224_secure_dirichlet_fedavg')
CHECK_ROOT = Path('checkpoints/high_resolution/native224_secure_dirichlet_fedavg')


def alpha_name(value):
    return str(int(value)) if float(value).is_integer() else str(value)


def experiment_name(alpha, seed, tag):
    base = f'alpha{alpha_name(alpha)}_seed{seed}'
    if tag:
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,40}', tag):
            raise ValueError('tag may contain only letters, numbers, underscore, hyphen')
        return f'{tag}_{base}'
    return base


def snapshot(model):
    return {k: value.detach().cpu().clone() for k, value in model.state_dict().items()}


def state_from_delta(base_state, delta):
    """Restore tensors from an aggregate floating state-vector delta."""
    result = {}
    offset = 0
    for key, original in base_state.items():
        if not torch.is_floating_point(original):
            # Existing native model has only floating state entries (4601 values).
            raise RuntimeError(f'Unsupported nonfloating state tensor: {key}')
        size = original.numel()
        slice_ = np.asarray(delta[offset:offset + size], dtype=np.float64)
        if slice_.size != size:
            raise RuntimeError('Aggregate vector too short')
        updated = original.to(torch.float64) + torch.as_tensor(slice_.copy()).reshape(original.shape)
        result[key] = updated.to(dtype=original.dtype)
        offset += size
    if offset != len(delta):
        raise RuntimeError(f'Aggregate has extra values: {len(delta) - offset}')
    return result


def validate_partition(partition, alpha, dataset_len=None, labels=None):
    """Strictly validate the exact saved plaintext experimental allocation."""
    if not math.isclose(float(partition['alpha']), float(alpha), abs_tol=1e-12):
        raise RuntimeError('Partition alpha does not match requested alpha')
    train_indices = [int(x) for x in partition['train_indices']]
    val_indices = [int(x) for x in partition['val_indices']]
    clients = [[int(i) for i in x] for x in partition['client_indices']]
    sizes = [len(x) for x in clients]
    if len(clients) != CLIENTS or len(train_indices) != TRAIN_SIZE or len(val_indices) != VAL_SIZE:
        raise RuntimeError('Partition does not contain 5 clients, 1000 train and 200 validation indices')
    if any(n < 20 for n in sizes) or sizes != list(partition['client_sizes']):
        raise RuntimeError('Partition has unexpectedly small clients or inconsistent client sizes')
    joined = [i for c in clients for i in c]
    if len(joined) != len(set(joined)) or set(joined) != set(train_indices):
        raise RuntimeError('Partition contains missing/duplicate/wrong training indices')
    if len(set(train_indices)) != TRAIN_SIZE or len(set(val_indices)) != VAL_SIZE:
        raise RuntimeError('Selected split contains duplicated indices')
    if dataset_len is not None:
        if min(train_indices) < 0 or max(train_indices) >= dataset_len:
            raise RuntimeError('Train indices out of dataset bounds')
    if labels is not None:
        class_counts = np.stack([np.bincount(labels[idx], minlength=CLASSES) for idx in clients])
        if not np.array_equal(class_counts, np.asarray(partition['class_counts'])):
            raise RuntimeError('Class counts differ from saved plaintext partition')
    return train_indices, val_indices, clients, sizes


def verify_selected_indices(train_dataset, val_dataset, train_indices, val_indices):
    """Check the same deterministic subset selection as the plaintext experiment."""
    rng = np.random.default_rng(DATA_SEED)
    expected_train = rng.choice(len(train_dataset), TRAIN_SIZE, replace=False).tolist()
    expected_val = rng.choice(len(val_dataset), VAL_SIZE, replace=False).tolist()
    if train_indices != expected_train or val_indices != expected_val:
        raise RuntimeError('Saved partition is not the original fixed train/val selection')


def evaluate(model, loader):
    model.eval()
    targets, guesses = [], []
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for images, labels in loader:
            labels = labels.view(-1).long()
            logits = model(images)
            total_loss += nn.functional.cross_entropy(logits, labels, reduction='sum').item()
            total_count += int(labels.numel())
            guesses.extend(logits.argmax(1).tolist())
            targets.extend(labels.tolist())
    return {
        'accuracy': float(accuracy_score(targets, guesses)),
        'macro_f1': float(f1_score(targets, guesses, labels=list(range(CLASSES)),
                                   average='macro', zero_division=0)),
        'loss': float(total_loss / total_count),
        'predictions': guesses,
    }


class LightweightSecureCoordinator:
    """In-process keyless coordinator with signed-update authentication.

    Role is *not* a network service. Only ML-DSA public keys, not CKKS secret keys,
    are passed in. Decryption and independent aggregate verification happen outside.
    """

    def __init__(self, public_keys, expected_counts):
        self.authentication = SecureAggregationServer(public_keys)
        self.aggregation = UntrustedAggregationRole()
        self.expected_counts = dict(expected_counts)
        self.clear_round()
        if hasattr(self.aggregation, 'he') or hasattr(self.aggregation, 'decrypt_vector'):
            raise RuntimeError('Aggregation role must not have a decryptor')

    def clear_round(self):
        self.ciphertexts = {}
        self.counts = {}
        self.signature_verify_seconds = 0.0

    def accept(self, submission, expected_round, expected_model_version):
        cid = int(submission['client_id'])
        if cid not in self.expected_counts or cid in self.ciphertexts:
            raise RuntimeError(f'Unexpected or duplicated client ID {cid}')
        if int(submission['number_of_samples']) != self.expected_counts[cid]:
            raise RuntimeError(f'Sample-count mismatch for client {cid}')
        # Prevent a signed serialized payload differing from the live encrypted object.
        if [c.to_bytes() for c in submission['encrypted_chunks']] != submission['serialized_chunks']:
            raise RuntimeError(f'Live/serialized ciphertext mismatch for client {cid}')
        ok, reason, elapsed = self.authentication.verify_submission(
            submission, expected_round=expected_round,
            expected_model_version=expected_model_version)
        self.signature_verify_seconds += elapsed
        if not ok:
            raise RuntimeError(f'ML-DSA submission rejected for client {cid}: {reason}')
        self.ciphertexts[cid] = submission['encrypted_chunks']
        self.counts[cid] = self.expected_counts[cid]

    def finalize(self):
        expected = set(self.expected_counts)
        if set(self.ciphertexts) != expected:
            raise RuntimeError(f'Missing signed clients: {sorted(expected - set(self.ciphertexts))}')
        ids = sorted(expected)
        chunks = [self.ciphertexts[cid] for cid in ids]
        counts = [self.counts[cid] for cid in ids]
        result = self.aggregation.aggregate(chunks, counts)
        return result, chunks, counts


def write_history(path, rows, fields):
    # Atomic replacement prevents an interrupted write from truncating the history.
    partial = path.with_suffix('.tmp')
    with partial.open('w', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(path)


def get_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=SEEDS, default=42)
    parser.add_argument('--alpha', type=float, choices=ALPHAS, required=True)
    parser.add_argument('--max-rounds', type=int, default=300)
    parser.add_argument('--min-rounds', type=int, default=50)
    parser.add_argument('--patience', type=int, default=40)
    parser.add_argument('--min-delta', type=float, default=0.001)
    parser.add_argument('--local-epochs', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--torch-threads', type=int, default=2)
    parser.add_argument('--ckks-tolerance', type=float, default=1e-4)
    parser.add_argument('--tag', default='', help='Optional namespace, e.g. smoke (prevents pilot/full collision)')
    parser.add_argument('--data-root', default=None)
    parser.add_argument('--check-only', action='store_true',
                        help='Validate saved partition and dependencies without loading images')
    args = parser.parse_args(argv)
    if not (0 < args.min_rounds <= args.max_rounds):
        parser.error('0 < min-rounds <= max-rounds is required')
    if args.patience < 1 or args.min_delta < 0 or args.local_epochs < 1 or args.batch_size < 1:
        parser.error('Invalid early stopping, local epochs or batch size settings')
    if args.torch_threads < 1 or args.ckks_tolerance <= 0:
        parser.error('Invalid torch-threads or ckks-tolerance')
    return args


def main(argv=None):
    args = get_args(argv)
    if DATA_FLAG != 'pathmnist':
        raise SystemExit('STOP: Expected DATA_FLAG=pathmnist')
    name = experiment_name(args.alpha, args.seed, args.tag)
    original_partition_path = PLAIN_ROOT / f'alpha{alpha_name(args.alpha)}_seed{args.seed}' / 'partition.json'
    if not original_partition_path.is_file():
        raise FileNotFoundError(f'Missing original plaintext partition: {original_partition_path}')
    partition = json.loads(original_partition_path.read_text())
    train_indices, val_indices, clients, sizes = validate_partition(partition, args.alpha)
    output = SECURE_ROOT / name
    ckpt = CHECK_ROOT / name
    best_path = ckpt / 'best_val_macro_f1.pt'
    if output.exists() or ckpt.exists():
        raise SystemExit(f'STOP: Existing secure output/checkpoint; no overwrite: {output} / {ckpt}')
    print(f'[CHECK] alpha={args.alpha:g} seed={args.seed} partition={original_partition_path}', flush=True)
    print(f'[CHECK] 224x224 | 5 client sizes={sizes} | 1000 training / 200 val', flush=True)
    if args.check_only:
        print('[CHECK OK] Saved original partition verified; no outputs or training', flush=True)
        return

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.torch_threads)
    torch.use_deterministic_algorithms(True, warn_only=True)

    preprocessing = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    cls = getattr(medmnist, INFO[DATA_FLAG]['python_class'])
    kwargs = dict(size=224, transform=preprocessing, mmap_mode='r', download=True)
    if args.data_root:
        kwargs['root'] = args.data_root
    print('[DATA] Loading PathMNIST 224x224 train/validation (no test)...', flush=True)
    train_dataset = cls(split='train', **kwargs)
    val_dataset = cls(split='val', **kwargs)
    if tuple(train_dataset.imgs.shape[1:3]) != (224, 224):
        raise RuntimeError('Training dataset is not native 224x224')
    if tuple(val_dataset.imgs.shape[1:3]) != (224, 224):
        raise RuntimeError('Validation dataset is not native 224x224')
    validate_partition(partition, args.alpha, len(train_dataset),
                       np.asarray(train_dataset.labels).reshape(-1))
    verify_selected_indices(train_dataset, val_dataset, train_indices, val_indices)
    val_loader = DataLoader(Subset(val_dataset, val_indices), batch_size=16,
                            shuffle=False, num_workers=0)

    global_model = HQNN224NativePooled()
    n_params = sum(p.numel() for p in global_model.parameters() if p.requires_grad)
    base_vector, _ = flatten_state_dict(snapshot(global_model))
    if n_params != 4601 or len(base_vector) != 4601:
        raise RuntimeError(f'Architecture/vector mismatch ({n_params}, {len(base_vector)}), expected 4601')

    # No output is created until dataset + partition + architecture checks pass.
    output.mkdir(parents=True)
    ckpt.mkdir(parents=True)
    (output / 'partition_reference.json').write_text(json.dumps({
        'source': str(original_partition_path), 'seed': args.seed, 'alpha': args.alpha,
        'partition_seed': partition.get('partition_seed'),
        'partition_attempts': partition.get('partition_attempts'),
        'client_sizes': sizes, 'class_counts': partition['class_counts'],
        'partition_reused_exactly': True,
    }, indent=2))
    setup_start = time.perf_counter()
    trusted_verifier = CKKSAggregator()
    signers = {cid: MLDSAClient(cid) for cid in range(1, CLIENTS + 1)}
    coordinator = LightweightSecureCoordinator(
        {cid: signers[cid].public_key for cid in signers},
        {cid: sizes[cid - 1] for cid in signers},
    )
    setup_seconds = time.perf_counter() - setup_start
    criterion = nn.CrossEntropyLoss()
    history = []
    best_f1 = float('-inf')
    best_round = 0
    patience_anchor = float('-inf')
    stale_rounds = 0
    stopped_early = False
    start_time = time.perf_counter()
    print(f'[SECURE START] {name} | params={n_params} | CKKS + ML-DSA + keyless coordinator', flush=True)
    print(f'[SECURE START] max_rounds={args.max_rounds}, min_rounds={args.min_rounds}, '
          f'patience={args.patience}, min_delta={args.min_delta}, local_epochs={args.local_epochs}', flush=True)

    fields = [
        'round', 'seed', 'alpha', 'plain_accuracy', 'secure_accuracy',
        'plain_macro_f1', 'secure_macro_f1', 'plain_loss', 'secure_loss',
        'best_val_macro_f1', 'stale_rounds', 'prediction_disagreements',
        'max_ckks_delta_error', 'client_train_seconds', 'plain_aggregate_seconds',
        'encrypt_seconds', 'sign_seconds', 'verify_signature_seconds',
        'encrypted_aggregate_seconds', 'recompute_seconds', 'aggregate_verify_seconds',
        'decrypt_seconds', 'validation_seconds', 'round_seconds',
        'ciphertext_signature_bytes', 'omission_rejected',
    ]

    for rnd in range(1, args.max_rounds + 1):
        round_start = time.perf_counter()
        base_state = snapshot(global_model)
        global_vec, _ = flatten_state_dict(base_state)
        coordinator.clear_round()
        updates = []
        train_seconds = encrypt_seconds = sign_seconds = 0.0
        message_bytes = 0

        for i, indices in enumerate(clients):
            cid = i + 1
            local = HQNN224NativePooled()
            local.load_state_dict(base_state)
            loader = DataLoader(
                Subset(train_dataset, indices), batch_size=args.batch_size,
                shuffle=True, num_workers=0,
                generator=torch.Generator().manual_seed(args.seed + 1000 * rnd + i),
            )
            optimizer = torch.optim.Adam(local.parameters(), lr=0.003)
            local.train()
            t0 = time.perf_counter()
            for _ in range(args.local_epochs):
                for images, labels in loader:
                    labels = labels.reshape(-1).long()
                    optimizer.zero_grad()
                    loss = criterion(local(images), labels)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f'Nonfinite loss: {name} round={rnd} client={cid}')
                    loss.backward()
                    qgrad = local.quantum.weights.grad
                    if qgrad is None or not torch.isfinite(qgrad).all():
                        raise RuntimeError(f'Invalid quantum gradient: {name} round={rnd} client={cid}')
                    optimizer.step()
            train_seconds += time.perf_counter() - t0
            local_vec, _ = flatten_state_dict(snapshot(local))
            if len(local_vec) != len(global_vec):
                raise RuntimeError('Client/global vector length mismatch')
            delta = local_vec - global_vec
            updates.append(delta)

            t0 = time.perf_counter()
            encrypted = trusted_verifier.encrypt_vector(delta)
            encrypt_seconds += time.perf_counter() - t0
            submission = create_submission(
                client_id=cid, round_number=rnd, model_version=rnd - 1,
                number_of_samples=len(indices), encrypted_chunks=encrypted,
                signer=signers[cid],
            )
            sign_seconds += submission['signing_time']
            coordinator.accept(submission, expected_round=rnd,
                               expected_model_version=rnd - 1)
            message_bytes += (sum(map(len, submission['serialized_chunks']))
                              + len(submission['signature']))

        t0 = time.perf_counter()
        plain_delta = np.average(np.stack(updates), axis=0, weights=sizes)
        plain_seconds = time.perf_counter() - t0

        t0 = time.perf_counter()
        secure_chunks, accepted_chunks, accepted_counts = coordinator.finalize()
        secure_aggregate_seconds = time.perf_counter() - t0
        if accepted_counts != sizes:
            raise RuntimeError('Coordinator changed client sample counts/order')

        # Trusted, key-owning verifier is distinct from keyless coordinator.
        t0 = time.perf_counter()
        expected_chunks = weighted_ckks_aggregate(accepted_chunks, accepted_counts)
        recompute_seconds = time.perf_counter() - t0
        t0 = time.perf_counter()
        honest_check = verify_aggregate(trusted_verifier, secure_chunks,
                                        expected_chunks, len(global_vec))
        omitted = coordinator.aggregation.aggregate(accepted_chunks[:-1],
                                                    accepted_counts[:-1])
        omission_check = verify_aggregate(trusted_verifier, omitted,
                                          expected_chunks, len(global_vec))
        verify_seconds = time.perf_counter() - t0
        if not honest_check['accepted']:
            raise RuntimeError(f'Authenticated correct aggregate rejected: round {rnd}')
        if omission_check['accepted']:
            raise RuntimeError(f'Client omission was not detected: round {rnd}')

        t0 = time.perf_counter()
        secure_delta = np.asarray(trusted_verifier.decrypt_vector(
            secure_chunks, len(global_vec)), dtype=np.float64)
        decrypt_seconds = time.perf_counter() - t0
        error = float(np.max(np.abs(plain_delta - secure_delta)))
        if not np.isfinite(error) or error > args.ckks_tolerance:
            raise RuntimeError(f'CKKS numerical mismatch round {rnd}: {error:.3e}')

        # The next round uses the SECURE aggregate, never a plaintext shortcut.
        global_model.load_state_dict(state_from_delta(base_state, secure_delta))
        plain_model = HQNN224NativePooled()
        plain_model.load_state_dict(state_from_delta(base_state, plain_delta))
        t0 = time.perf_counter()
        plain_metrics = evaluate(plain_model, val_loader)
        secure_metrics = evaluate(global_model, val_loader)
        validation_seconds = time.perf_counter() - t0
        prediction_disagreements = sum(
            a != b for a, b in zip(plain_metrics['predictions'], secure_metrics['predictions'])
        )
        score = secure_metrics['macro_f1']
        if score > best_f1:
            best_f1 = score
            best_round = rnd
            torch.save({
                'round': rnd, 'model_state': snapshot(global_model),
                'seed': args.seed, 'alpha': args.alpha,
                'client_indices': clients, 'val_indices': val_indices,
                'val_macro_f1': score,
                'val_accuracy': secure_metrics['accuracy'],
                'val_loss': secure_metrics['loss'],
                'architecture': 'HQNN224NativePooled',
                'checkpoint_selection': 'best_validation_macro_f1',
                'security': 'CKKS + ML-DSA + local keyless coordinator and trusted verifier',
            }, best_path)
        if score > patience_anchor + args.min_delta:
            patience_anchor = score
            stale_rounds = 0
        else:
            stale_rounds += 1

        row = {
            'round': rnd, 'seed': args.seed, 'alpha': args.alpha,
            'plain_accuracy': plain_metrics['accuracy'],
            'secure_accuracy': secure_metrics['accuracy'],
            'plain_macro_f1': plain_metrics['macro_f1'],
            'secure_macro_f1': score,
            'plain_loss': plain_metrics['loss'],
            'secure_loss': secure_metrics['loss'],
            'best_val_macro_f1': best_f1,
            'stale_rounds': stale_rounds,
            'prediction_disagreements': prediction_disagreements,
            'max_ckks_delta_error': error,
            'client_train_seconds': train_seconds,
            'plain_aggregate_seconds': plain_seconds,
            'encrypt_seconds': encrypt_seconds,
            'sign_seconds': sign_seconds,
            'verify_signature_seconds': coordinator.signature_verify_seconds,
            'encrypted_aggregate_seconds': secure_aggregate_seconds,
            'recompute_seconds': recompute_seconds,
            'aggregate_verify_seconds': verify_seconds,
            'decrypt_seconds': decrypt_seconds,
            'validation_seconds': validation_seconds,
            'round_seconds': time.perf_counter() - round_start,
            'ciphertext_signature_bytes': message_bytes,
            'omission_rejected': True,
        }
        history.append(row)
        write_history(output / 'history.csv', history, fields)
        print(
            f'[ROUND] alpha={args.alpha:g} seed={args.seed} {rnd}/{args.max_rounds} '
            f'secure_acc={secure_metrics["accuracy"]:.2%} '
            f'secure_F1={score:.4f} plain_paired_F1={plain_metrics["macro_f1"]:.4f} '
            f'best={best_f1:.4f} patience={stale_rounds}/{args.patience} '
            f'CKKS_error={error:.2e} disagreements={prediction_disagreements} '
            f'time={row["round_seconds"]:.1f}s',
            flush=True,
        )
        if rnd >= args.min_rounds and stale_rounds >= args.patience:
            stopped_early = True
            print('[EARLY STOPPING TRIGGERED]', flush=True)
            break

    summary = {
        'architecture': 'HQNN224NativePooled',
        'seed': args.seed, 'alpha': args.alpha,
        'client_count': CLIENTS, 'client_sizes': sizes,
        'training_images': TRAIN_SIZE, 'validation_images': VAL_SIZE,
        'image_size': [224, 224],
        'max_rounds': args.max_rounds,
        'completed_rounds': len(history),
        'stopped_early': stopped_early,
        'patience': args.patience, 'min_rounds': args.min_rounds,
        'min_delta': args.min_delta, 'local_epochs': args.local_epochs,
        'best_val_macro_f1': best_f1, 'best_round': best_round,
        'checkpoint_selection': 'best_validation_macro_f1',
        'security': 'CKKS + ML-DSA; in-process keyless coordinator + trusted verifier',
        'key_setup_seconds': setup_seconds,
        'max_ckks_error_all_rounds': max(r['max_ckks_delta_error'] for r in history),
        'total_cryptography_seconds': sum(r[k] for r in history for k in (
            'encrypt_seconds', 'sign_seconds', 'verify_signature_seconds',
            'encrypted_aggregate_seconds', 'recompute_seconds',
            'aggregate_verify_seconds', 'decrypt_seconds')),
        'total_client_training_seconds': sum(r['client_train_seconds'] for r in history),
        'total_submission_bytes': sum(r['ciphertext_signature_bytes'] for r in history),
        'all_omission_checks_rejected': all(r['omission_rejected'] for r in history),
        'prediction_disagreements_total': sum(r['prediction_disagreements'] for r in history),
        'wall_seconds': time.perf_counter() - start_time,
        'partition_reused_exactly': True,
        'limitations': ('In-process emulation, single trusted CKKS key-owning verifier; '
                        'not network-isolated or threshold-secure. Independent test '
                        'evaluation must be performed separately.'),
    }
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print('[EXPERIMENT COMPLETED]\n' + json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
