#!/usr/bin/env python3
"""Microbenchmark for existing QNN CKKS aggregation implementation.
Run in the same directory as qnn_ckks_mldsa_attack_test_fixed.py.
"""
import argparse
import csv
import statistics
import time
from pathlib import Path

import numpy as np
from Pyfhel import Pyfhel

from config import CKKS_POLY_MODULUS_DEGREE, CKKS_QI_SIZES, CKKS_SCALE_BITS
from qnn_ckks_mldsa_attack_test_fixed import encrypt_vector, UntrustedCoordinator, TrustedVerifier


def measure(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--clients', type=int, default=5)
    parser.add_argument('--parameters', type=int, default=369)
    parser.add_argument('--repetitions', type=int, default=30)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', default='qnn_crypto_overhead_microbenchmark.csv')
    args = parser.parse_args()
    if min(args.clients, args.parameters, args.repetitions) < 1:
        parser.error('clients, parameters and repetitions must be positive')

    rng = np.random.default_rng(args.seed)
    he = Pyfhel()
    he.contextGen(scheme='CKKS', n=CKKS_POLY_MODULUS_DEGREE,
                  scale=2 ** CKKS_SCALE_BITS, qi_sizes=CKKS_QI_SIZES)
    he.keyGen()
    # Each iteration uses fresh updates, so all timing is for actual operations.
    rows = []
    for repetition in range(args.repetitions):
        updates = [rng.normal(0, 0.1, args.parameters).astype(np.float64)
                   for _ in range(args.clients)]
        counts = rng.integers(100, 301, size=args.clients)
        weights = counts.astype(np.float64) / counts.sum()
        plain, t_plain = measure(lambda: np.average(np.stack(updates), axis=0, weights=weights))
        encrypted, t_encrypt = measure(lambda: [encrypt_vector(he, update) for update in updates])
        aggregate, t_aggregate = measure(lambda: UntrustedCoordinator.aggregate(encrypted, weights))
        decrypted, t_decrypt = measure(lambda: np.concatenate([he.decryptFrac(c) for c in aggregate])[:args.parameters])
        # No authentication measured here: this isolates aggregation-verification cost.
        submissions = [{'count': int(count), 'ciphertexts': chunks}
                       for count, chunks in zip(counts, encrypted)]
        verifier = TrustedVerifier(he, {}, range(1, args.clients + 1))
        (accepted, deviation), t_verify = measure(
            lambda: verifier.verify_aggregate(submissions, aggregate, args.parameters))
        max_error = float(np.max(np.abs(plain - decrypted)))
        if not accepted or max_error > 2e-5:
            raise RuntimeError(f'Verification/accuracy failure in repetition {repetition + 1}: '
                               f'accepted={accepted}, error={max_error}, deviation={deviation}')
        ciphertext_bytes = sum(len(c.to_bytes()) for parts in encrypted for c in parts)
        plain_bytes = sum(update.nbytes for update in updates)
        rows.append({
            'repetition': repetition + 1,
            'plaintext_aggregation_seconds': t_plain,
            'ckks_encryption_seconds': t_encrypt,
            'ckks_aggregation_seconds': t_aggregate,
            'ckks_decryption_seconds': t_decrypt,
            'trusted_aggregate_verification_seconds': t_verify,
            'raw_plaintext_bytes': plain_bytes,
            'serialized_ciphertext_bytes': ciphertext_bytes,
            'max_abs_error': max_error,
        })
        print(f'Repetition {repetition + 1}/{args.repetitions}: '
              f'plain={t_plain*1000:.3f}ms, ckks_agg={t_aggregate*1000:.3f}ms, '
              f'decrypt={t_decrypt*1000:.3f}ms, verify={t_verify*1000:.3f}ms, '
              f'error={max_error:.3e}', flush=True)

    with open(args.output, 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print('\nSUMMARY (mean ± sample SD, milliseconds unless noted)')
    for key in ('plaintext_aggregation_seconds', 'ckks_encryption_seconds',
                'ckks_aggregation_seconds', 'ckks_decryption_seconds',
                'trusted_aggregate_verification_seconds'):
        values = [r[key] * 1000 for r in rows]
        sd = statistics.stdev(values) if len(values) > 1 else 0.0
        print(f'{key}: {statistics.mean(values):.4f} ± {sd:.4f} ms')
    print(f'Raw parameter bytes per round: {rows[0]["raw_plaintext_bytes"]}')
    print(f'CKKS ciphertext bytes per round: {rows[0]["serialized_ciphertext_bytes"]}')
    print(f'Ciphertext/raw parameter ratio: '
          f'{rows[0]["serialized_ciphertext_bytes"] / rows[0]["raw_plaintext_bytes"]:.2f}x')
    print(f'CSV saved: {Path(args.output).resolve()}')


if __name__ == '__main__':
    main()

