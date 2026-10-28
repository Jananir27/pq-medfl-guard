#!/usr/bin/env python3
"""Teacher-guided 5-client PathMNIST FL with paired plaintext/CKKS FedAvg,
ML-DSA-65 authenticated submissions and malicious-aggregate checks.

Single-process security research prototype: trusted verifier owns CKKS secret
key and receives a complete authentic submission roster independently of the
coordinator. Centralized teacher pretraining is assumed. This is not a deployed
privacy-preserving FL system, and verifier recomputation is not a ZK proof.

Requires existing project files:
 federated_qnn_teacher_guided.py, compare_classical_qnn_multiseed.py,
 client_qnn.py (clone_for_client support), model_utils.py,
 qnn_ckks_mldsa_attack_test_fixed.py, config.py, model_qnn.py.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset, DataLoader
from client_qnn import QNNClient
from Pyfhel import Pyfhel
from dilithium_py.ml_dsa import ML_DSA_65

from compare_classical_qnn_multiseed import ClassicalCNN, datasets, seed_all
from federated_qnn_teacher_guided import (TeacherGuidedQNN, teacher_cache,
    calibrate_adapter, evaluate)
from src.federated.model_utils import flatten_state_dict, restore_state_dict
from config import CKKS_POLY_MODULUS_DEGREE, CKKS_QI_SIZES, CKKS_SCALE_BITS
from qnn_ckks_mldsa_attack_test_fixed import (UntrustedCoordinator,
    TrustedVerifier, canonical_message, encrypt_vector)


def save_csv(path, rows):
    if not rows:
        return
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def decrypt_vector(he, ciphertexts, length):
    result = np.concatenate([np.asarray(he.decryptFrac(c), dtype=np.float64)
                             for c in ciphertexts])[:length]
    if len(result) != length or not np.isfinite(result).all():
        raise RuntimeError('Invalid decrypted aggregate')
    return result


def unequal_clients(subset, args, round_number):
    """Disjoint, deterministic, unequal partitions make wrong-weight attacks observable."""
    n = len(subset)
    sizes = np.array([1, 2, 3, 4, 5], dtype=np.float64)
    raw = sizes / sizes.sum() * n
    counts = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - counts))[:n - counts.sum()]:
        counts[i] += 1
    if np.any(counts < 1) or len(set(counts.tolist())) != 5:
        raise ValueError('Need enough FL samples for five distinct nonempty client counts')
    start = 0
    clients = []
    for cid, count in enumerate(counts, 1):
        idx = list(range(start, start + int(count)))
        start += int(count)
        generator = torch.Generator().manual_seed(args.seed * 100000 + round_number * 100 + cid)
        loader = DataLoader(Subset(subset, idx), batch_size=args.batch_size,
                            shuffle=True, generator=generator, num_workers=0)
        clients.append(QNNClient(cid, loader, learning_rate=args.lr,
                                 local_epochs=args.local_epochs))
    return clients


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--data-seed', type=int, default=42)
    p.add_argument('--train-size', type=int, default=1000)
    p.add_argument('--calibration-size', type=int, default=300)
    p.add_argument('--val-size', type=int, default=200)
    p.add_argument('--clients', type=int, default=5)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--rounds', type=int, default=1)
    p.add_argument('--local-epochs', type=int, default=1)
    p.add_argument('--lr', type=float, default=0.003)
    p.add_argument('--ridge', type=float, default=1.0)
    p.add_argument('--source-prefix', default='experiment6_5k')
    p.add_argument('--prefix', default='federated_qnn_guided_secure_smoke')
    p.add_argument('--method', choices=['random', 'mapped'], default='random')
    p.add_argument('--ckks-error-limit', type=float, default=2e-5)
    args = p.parse_args()
    if min(args.train_size, args.calibration_size, args.val_size, args.clients,
           args.batch_size, args.rounds, args.local_epochs) < 1:
        p.error('Sizes, clients, rounds and local epochs must be positive')
    if args.calibration_size >= args.train_size or args.clients != 5 or args.clients > args.train_size - args.calibration_size:
        p.error('Require five clients and at least one FL sample per client')
    if min(args.lr, args.ridge, args.ckks_error_limit) <= 0:
        p.error('Learning rate, ridge and CKKS error limit must be positive')

    torch.set_num_threads(2)
    seed_all(args.seed)
    train, val_loader, _, _ = datasets(args.data_seed, args.train_size,
                                        args.val_size, args.batch_size)
    fl_size = args.train_size - args.calibration_size
    fl = Subset(train, list(range(fl_size)))
    calibration = Subset(train, list(range(fl_size, args.train_size)))
    ckpt = Path(f'{args.source_prefix}_seed{args.seed}_source_final.pt')
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)
    teacher = ClassicalCNN()
    teacher.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad_(False)
    z_cal, h_cal = teacher_cache(teacher, calibration, args.batch_size)
    z_fl, _ = teacher_cache(teacher, fl, args.batch_size)
    mu = torch.cat([z_fl, z_cal]).mean(0)
    mapped_angles = torch.pi * torch.tanh(teacher.hidden.weight.detach() @ mu
                                         + teacher.hidden.bias.detach())
    seed_all(args.seed + 10000)
    model = TeacherGuidedQNN(teacher)
    if args.method == 'mapped':
        with torch.no_grad():
            model.quantum.weights.copy_(mapped_angles.reshape_as(model.quantum.weights))
    model.head.load_state_dict(teacher.classifier.state_dict())
    mse = calibrate_adapter(model, z_cal, h_cal, args.batch_size, args.ridge)
    initial_loss, initial_acc = evaluate(model, val_loader)
    print(f'Teacher={ckpt}; method={args.method}; FL={fl_size}; calibration={args.calibration_size}; '
          f'val={args.val_size}; clients=5; rounds={args.rounds}', flush=True)
    print(f'Calibration MSE={mse:.6f}; round 0 validation={initial_acc:.2f}%', flush=True)

    he = Pyfhel()
    he.contextGen(scheme='CKKS', n=CKKS_POLY_MODULUS_DEGREE,
                  scale=2**CKKS_SCALE_BITS, qi_sizes=CKKS_QI_SIZES)
    he.keyGen()
    signers = {cid: ML_DSA_65.keygen() for cid in range(1, 6)}
    verifier = TrustedVerifier(he, {cid: kp[0] for cid, kp in signers.items()}, range(1, 6))
    coordinator = UntrustedCoordinator()
    history = [dict(round=0, method=args.method, plaintext_accuracy=initial_acc,
                    ckks_accuracy=initial_acc, plaintext_loss=initial_loss,
                    ckks_loss=initial_loss, max_abs_ckks_error=0., round_seconds=0.)]
    attacks = []
    previous_honest = None
    prefix = Path(args.prefix)
    # The two branches always receive identical local updates each round.
    plaintext_model = model.clone_for_client()
    secure_model = model.clone_for_client()
    for rnd in range(1, args.rounds + 1):
        t0 = time.perf_counter()
        global_vector, metadata = flatten_state_dict(secure_model.state_dict())
        global_vector = np.asarray(global_vector, dtype=np.float64)
        submissions = []
        local_results = []
        for client in unequal_clients(fl, args, rnd):
            result = client.train(secure_model, torch.device('cpu'))
            local_results.append(result)
            local_vector, _ = flatten_state_dict(result['model_parameters'])
            update = np.asarray(local_vector, dtype=np.float64) - global_vector
            ciphertexts = encrypt_vector(he, update)
            serialized = [c.to_bytes() for c in ciphertexts]
            cid = result['client_id']
            count = result['number_of_samples']
            msg = canonical_message(cid, rnd, rnd - 1, count, serialized)
            signature = ML_DSA_65.sign(signers[cid][1], msg)
            submissions.append(dict(client_id=cid, round=rnd, model_version=rnd - 1,
                                    count=count, ciphertexts=ciphertexts,
                                    serialized=serialized, message=msg,
                                    signature=signature))
            print(f'round {rnd} client {cid}: samples={count} loss={result["loss"]:.4f}', flush=True)
        # Test a tampered signature without consuming the legitimate roster.
        bad = [dict(s) for s in submissions]
        bad[0]['signature'] = bytes([bad[0]['signature'][0] ^ 1]) + bad[0]['signature'][1:]
        try:
            verifier.validate_submissions(bad, rnd, rnd - 1)
        except ValueError:
            tamper_rejected = True
        else:
            tamper_rejected = False
        attacks.append(dict(round=rnd, case='tampered_signature', expected_accept=False,
                            accepted=not tamper_rejected, test_pass=tamper_rejected,
                            max_absolute_deviation=''))
        if not tamper_rejected:
            raise RuntimeError('Tampered signature was accepted; refusing model update')
        verifier.validate_submissions(submissions, rnd, rnd - 1)
        chunks = [s['ciphertexts'] for s in submissions]
        counts = np.array([s['count'] for s in submissions], dtype=np.float64)
        weights = counts / counts.sum()
        honest = coordinator.aggregate(chunks, weights)
        omitted = coordinator.aggregate(chunks[:-1], counts[:-1] / counts[:-1].sum())
        duplicate_counts = np.r_[counts, counts[0]]
        duplicated = coordinator.aggregate(chunks + [chunks[0]], duplicate_counts / duplicate_counts.sum())
        wrong_weights = coordinator.aggregate(chunks, [1. / len(chunks)] * len(chunks))
        cases = [('honest', honest, True), ('client_omission', omitted, False),
                 ('duplicate_inclusion', duplicated, False),
                 ('incorrect_equal_weights', wrong_weights, False)]
        if previous_honest is not None:
            cases.append(('stale_aggregate', previous_honest, False))
        for name, candidate, expected in cases:
            accepted, deviation = verifier.verify_aggregate(submissions, candidate,
                                                             len(global_vector))
            passed = (accepted == expected)
            attacks.append(dict(round=rnd, case=name, expected_accept=expected,
                                accepted=accepted, test_pass=passed,
                                max_absolute_deviation=deviation))
            print(f'round {rnd} {name}: accepted={accepted} expected={expected} '
                  f'deviation={deviation:.3e} {"PASS" if passed else "FAIL"}', flush=True)
        save_csv(f'{prefix}_attacks.csv', attacks)
        if not all(r['test_pass'] for r in attacks):
            raise RuntimeError('Security verification failed; global model NOT updated')

        # Reference plaintext weighted aggregation uses the SAME local models.
        expected_update = np.zeros_like(global_vector)
        for result, weight in zip(local_results, weights):
            local_vec, _ = flatten_state_dict(result['model_parameters'])
            expected_update += (np.asarray(local_vec, dtype=np.float64) - global_vector) * weight
        decrypted_update = decrypt_vector(he, honest, len(global_vector))
        max_error = float(np.max(np.abs(decrypted_update - expected_update)))
        if max_error > args.ckks_error_limit:
            raise RuntimeError(f'CKKS/plaintext numerical error {max_error:.3e} exceeds '
                               f'limit {args.ckks_error_limit:.3e}; no model update')
        plaintext_model.load_state_dict(restore_state_dict(global_vector + expected_update, metadata))
        secure_model.load_state_dict(restore_state_dict(global_vector + decrypted_update, metadata))
        pl_loss, pl_acc = evaluate(plaintext_model, val_loader)
        sec_loss, sec_acc = evaluate(secure_model, val_loader)
        elapsed = time.perf_counter() - t0
        history.append(dict(round=rnd, method=args.method, plaintext_accuracy=pl_acc,
                            ckks_accuracy=sec_acc, plaintext_loss=pl_loss,
                            ckks_loss=sec_loss, max_abs_ckks_error=max_error,
                            round_seconds=elapsed))
        save_csv(f'{prefix}_history.csv', history)
        torch.save(secure_model.state_dict(), f'{prefix}_ckks_final.pt')
        torch.save(plaintext_model.state_dict(), f'{prefix}_plaintext_final.pt')
        previous_honest = honest
        print(f'round {rnd}/{args.rounds}: plaintext={pl_acc:.2f}% CKKS={sec_acc:.2f}% '
              f'max_abs_error={max_error:.3e} time={elapsed:.1f}s', flush=True)
    print(f'Finished. History={prefix}_history.csv; attacks={prefix}_attacks.csv', flush=True)
    print('LIMITATION: single-process trusted-verifier prototype; centralized teacher pretraining.', flush=True)


if __name__ == '__main__':
    main()

