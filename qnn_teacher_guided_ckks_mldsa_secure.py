#!/usr/bin/env python3
"""Two-round secure continuation of a teacher-guided PathMNIST hybrid QNN.

Single-process research simulation. A trusted verifier holds the CKKS secret key
and a trusted authenticated roster; this is NOT distributed key isolation.
Only trainable parameters are encrypted. Frozen state remains unchanged.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
import argparse
import csv
import random
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from Pyfhel import Pyfhel
from dilithium_py.ml_dsa import ML_DSA_65

from compare_classical_qnn_multiseed import ClassicalCNN, datasets
from federated_qnn_teacher_guided import TeacherGuidedQNN
from client_qnn import QNNClient
from config import CKKS_POLY_MODULUS_DEGREE, CKKS_QI_SIZES, CKKS_SCALE_BITS
from qnn_ckks_mldsa_attack_test_fixed import (
    UntrustedCoordinator, TrustedVerifier, canonical_message, encrypt_vector,
)


def save_csv(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def trainable_spec(model):
    names = {name for name, p in model.named_parameters() if p.requires_grad}
    spec = [(name, tuple(t.shape), t.dtype, t.numel())
            for name, t in model.state_dict().items() if name in names]
    if not spec:
        raise ValueError('No trainable parameters found')
    return spec


def flatten_trainable(state, spec):
    return np.concatenate([
        state[name].detach().cpu().numpy().reshape(-1).astype(np.float64)
        for name, _, _, _ in spec
    ])


def apply_trainable_delta(model, global_state, delta, spec):
    updated = OrderedDict((name, value.detach().cpu().clone())
                          for name, value in global_state.items())
    pos = 0
    for name, shape, dtype, n in spec:
        updated[name] = torch.tensor(
            global_state[name].detach().cpu().numpy().astype(np.float64)
            + delta[pos:pos+n].reshape(shape), dtype=dtype)
        pos += n
    if pos != len(delta):
        raise ValueError('Unexpected aggregate length')
    model.load_state_dict(updated, strict=True)


@torch.no_grad()
def accuracy(model, loader):
    model.eval()
    correct = total = 0
    for x, y in loader:
        pred = model(x).argmax(dim=1)
        labels = y.view(-1).long()
        correct += (pred == labels).sum().item()
        total += len(labels)
    return 100 * correct / total


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--teacher-checkpoint', default='experiment6_5k_seed42_source_final.pt')
    p.add_argument('--checkpoint', default='qnn_fed_local2_seed42_five_mapped.pt')
    p.add_argument('--prefix', default='qnn_teacher_guided_secure_continuation_seed42')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--data-seed', type=int, default=42)
    p.add_argument('--train-size', type=int, default=1000)
    p.add_argument('--val-size', type=int, default=200)
    p.add_argument('--rounds', type=int, default=2)
    p.add_argument('--local-epochs', type=int, default=2)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--lr', type=float, default=0.003)
    p.add_argument('--tolerance', type=float, default=2e-5)
    args = p.parse_args()
    if args.train_size % 5:
        p.error('--train-size must be divisible by 5')
    for name in (args.teacher_checkpoint, args.checkpoint):
        if not Path(name).is_file():
            raise FileNotFoundError(name)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)

    train, val_loader, _, _ = datasets(args.data_seed, args.train_size,
                                       args.val_size, args.batch_size)
    teacher = ClassicalCNN()
    teacher.load_state_dict(torch.load(args.teacher_checkpoint, map_location='cpu', weights_only=True))
    teacher.eval()
    model = TeacherGuidedQNN(teacher)
    model.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=True))
    spec = trainable_spec(model)
    length = sum(n for _, _, _, n in spec)
    print(f'Checkpoint: {args.checkpoint}; trainable parameters: {length}', flush=True)
    print(f'Initial validation accuracy: {accuracy(model, val_loader):.2f}%', flush=True)

    partitions = np.array_split(np.arange(len(train)), 5)
    counts = [len(p) for p in partitions]
    assert counts == [args.train_size // 5] * 5
    he = Pyfhel()
    he.contextGen(scheme='CKKS', n=CKKS_POLY_MODULUS_DEGREE,
                  scale=2**CKKS_SCALE_BITS, qi_sizes=CKKS_QI_SIZES)
    he.keyGen()
    coordinator = UntrustedCoordinator()
    signers = {cid: ML_DSA_65.keygen() for cid in range(1, 6)}
    verifier = TrustedVerifier(he, {cid: keys[0] for cid, keys in signers.items()}, range(1, 6))
    # This module has a fixed SESSION identifier: no concurrent independent runs
    # should be treated as sharing a cryptographically isolated session.
    history, attack_rows = [], []
    previous_honest = None
    for rnd in range(1, args.rounds + 1):
        round_start = time.perf_counter()
        global_state = OrderedDict((k, v.detach().cpu().clone()) for k, v in model.state_dict().items())
        global_vec = flatten_trainable(global_state, spec)
        submissions, updates = [], []
        encrypt_seconds = sign_seconds = bytes_sent = 0
        for cid, indices in enumerate(partitions, 1):
            generator = torch.Generator().manual_seed(args.seed * 100000 + rnd * 100 + cid)
            loader = DataLoader(Subset(train, indices.tolist()), batch_size=args.batch_size,
                                shuffle=True, generator=generator, num_workers=0)
            client = QNNClient(cid, loader, learning_rate=args.lr, local_epochs=args.local_epochs)
            result = client.train(model, torch.device('cpu'))
            if result['client_id'] != cid or result['number_of_samples'] != counts[cid-1]:
                raise RuntimeError('Client identity or count mismatch')
            update = flatten_trainable(result['model_parameters'], spec) - global_vec
            updates.append(update)
            t = time.perf_counter()
            chunks = encrypt_vector(he, update)
            encrypt_seconds += time.perf_counter() - t
            serialized = [c.to_bytes() for c in chunks]
            msg = canonical_message(cid, rnd, rnd - 1, counts[cid-1], serialized)
            t = time.perf_counter()
            signature = ML_DSA_65.sign(signers[cid][1], msg)
            sign_seconds += time.perf_counter() - t
            bytes_sent += sum(map(len, serialized)) + len(signature)
            submissions.append(dict(client_id=cid, round=rnd, model_version=rnd-1,
                                    count=counts[cid-1], ciphertexts=chunks,
                                    serialized=serialized, message=msg, signature=signature))
            print(f'Round {rnd} client {cid}: loss={result["loss"]:.4f}', flush=True)

        t = time.perf_counter()
        verifier.validate_submissions(submissions, rnd, rnd - 1)
        authentication_seconds = time.perf_counter() - t
        weights = np.asarray(counts, dtype=np.float64) / sum(counts)
        chunks = [s['ciphertexts'] for s in submissions]
        honest = coordinator.aggregate(chunks, weights)
        omitted = coordinator.aggregate(chunks[:-1], weights[:-1] / weights[:-1].sum())
        dup_counts = counts + [counts[0]]
        duplicated = coordinator.aggregate(chunks + [chunks[0]],
                                            np.asarray(dup_counts) / sum(dup_counts))
        # Deliberately wrong for equal-size clients.
        wrong_weights = coordinator.aggregate(chunks, [0.30, 0.20, 0.20, 0.20, 0.10])
        cases = [('honest', honest, True), ('client_omission', omitted, False),
                 ('duplicate_inclusion', duplicated, False),
                 ('incorrect_weights', wrong_weights, False)]
        if previous_honest is not None:
            cases.append(('stale_aggregate', previous_honest, False))
        else:
            print('Round 1: stale aggregate replay deferred to round 2.', flush=True)
        round_results = []
        for name, candidate, expected in cases:
            t = time.perf_counter()
            accepted, deviation = verifier.verify_aggregate(submissions, candidate, length)
            elapsed = time.perf_counter() - t
            passed = accepted == expected
            row = dict(round=rnd, case=name, expected_accept=expected,
                       accepted=accepted, test_pass=passed,
                       max_absolute_deviation=deviation,
                       verification_seconds=elapsed)
            round_results.append(row)
            attack_rows.append(row)
            print(f'Round {rnd} {name}: accepted={accepted}, '
                  f'max_deviation={deviation:.3e}, {"PASS" if passed else "FAIL"}', flush=True)
        save_csv(Path(args.prefix + '_attacks.csv'), attack_rows)
        if not all(r['test_pass'] for r in round_results):
            raise RuntimeError('Integrity verification failed; model not updated')
        decrypted = np.concatenate([np.asarray(he.decryptFrac(c)) for c in honest])[:length]
        plaintext = np.average(np.stack(updates), axis=0, weights=counts)
        ckks_error = float(np.max(np.abs(decrypted - plaintext)))
        if not np.isfinite(ckks_error) or ckks_error > args.tolerance:
            raise RuntimeError(f'CKKS vs plaintext error too large: {ckks_error}')
        apply_trainable_delta(model, global_state, decrypted, spec)
        val_accuracy = accuracy(model, val_loader)
        history.append(dict(round=rnd, val_accuracy=val_accuracy,
                            ckks_plaintext_max_abs_error=ckks_error,
                            encryption_seconds=encrypt_seconds,
                            signing_seconds=sign_seconds,
                            authentication_seconds=authentication_seconds,
                            transmitted_bytes=bytes_sent,
                            round_seconds=time.perf_counter() - round_start))
        save_csv(Path(args.prefix + '_history.csv'), history)
        torch.save(model.state_dict(), args.prefix + '_verified.pt')
        previous_honest = honest
        print(f'Round {rnd}/{args.rounds}: val={val_accuracy:.2f}%, '
              f'CKKS error={ckks_error:.3e}; attacks passed', flush=True)
    print(f'Completed {args.rounds} secure continuation rounds.', flush=True)
    print(f'Attack checks passed: {sum(r["test_pass"] for r in attack_rows)}/{len(attack_rows)}', flush=True)
    print('LIMITATIONS: single-process trusted verifier; pretrained centralized teacher; '
          'continuation from plaintext-trained checkpoint; no distributed key isolation.', flush=True)


if __name__ == '__main__':
    main()

