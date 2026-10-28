"""Five-client CKKS + ML-DSA malicious coordinator proof-of-concept.

Loads a trained QNN checkpoint. Uses SYNTHETIC, deterministic model-update
vectors around that checkpoint, not actual client gradient/training updates.
The coordinator object has no CKKS secret key. A trusted verifier/key-holder
independently recomputes the expected aggregate from authenticated inputs.
All components execute in one process: this is not distributed key isolation.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from Pyfhel import Pyfhel
from dilithium_py.ml_dsa import ML_DSA_65
from model_qnn import HybridQNN
from src.federated.model_utils import flatten_state_dict
from config import CKKS_POLY_MODULUS_DEGREE, CKKS_QI_SIZES, CKKS_SCALE_BITS

CHECKPOINT = Path('federated_qnn_ckks_40rounds_ckks.pt')
RESULTS = Path('qnn_ckks_mldsa_attack_results.csv')
COUNTS = [100, 150, 200, 250, 300]
SEED = 42
TOLERANCE = 2e-5
SESSION = 'qnn-security-proof-of-concept-v1'


def canonical_message(client_id, round_number, version, count, chunks):
    digest = hashlib.sha256()
    for data in chunks:
        digest.update(len(data).to_bytes(8, 'big'))
        digest.update(data)
    message = dict(session=SESSION, client_id=client_id, round=round_number,
                   model_version=version, sample_count=count,
                   ciphertext_sha256=digest.hexdigest())
    return json.dumps(message, sort_keys=True, separators=(',', ':')).encode()


def encrypt_vector(he, vector):
    slots = CKKS_POLY_MODULUS_DEGREE // 2
    return [he.encryptFrac(np.ascontiguousarray(vector[i:i+slots], dtype=np.float64))
            for i in range(0, len(vector), slots)]


class UntrustedCoordinator:
    """Has ciphertexts and public metadata, but no Pyfhel secret-key object."""
    @staticmethod
    def aggregate(ciphertexts, weights):
        if len(ciphertexts) != len(weights) or not ciphertexts:
            raise ValueError('Invalid aggregate inputs')
        if len({len(parts) for parts in ciphertexts}) != 1:
            raise ValueError('Inconsistent ciphertext chunk counts')
        # Do not use Python sum(): it starts at integer zero, which Pyfhel
        # treats as a plaintext addition and can trigger CKKS scale mismatch.
        result = []
        for i in range(len(ciphertexts[0])):
            aggregate = ciphertexts[0][i] * float(weights[0])
            for parts, weight in zip(ciphertexts[1:], weights[1:]):
                aggregate = aggregate + (parts[i] * float(weight))
            result.append(aggregate)
        return result


class TrustedVerifier:
    def __init__(self, he, public_keys, expected_ids):
        self._he = he  # key material stays with trusted verifier in this simulation
        self.public_keys = public_keys
        self.expected_ids = set(expected_ids)
        self.used = set()

    def validate_submissions(self, submissions, round_number, version):
        if {s['client_id'] for s in submissions} != self.expected_ids:
            raise ValueError('Incomplete or duplicate client roster')
        if len(submissions) != len(self.expected_ids):
            raise ValueError('Duplicate client IDs')
        for s in submissions:
            cid = s['client_id']
            if s['round'] != round_number or s['model_version'] != version:
                raise ValueError('Stale or unexpected submission')
            key = (SESSION, cid, round_number, version)
            if key in self.used:
                raise ValueError('Repeated submission')
            serialized = [chunk.to_bytes() for chunk in s['ciphertexts']]
            if serialized != s['serialized']:
                raise ValueError('Ciphertext objects differ from signed bytes')
            msg = canonical_message(cid, s['round'], s['model_version'], s['count'], serialized)
            if msg != s['message'] or not ML_DSA_65.verify(self.public_keys[cid], msg, s['signature']):
                raise ValueError('ML-DSA signature or metadata invalid')
            if s['count'] <= 0:
                raise ValueError('Invalid sample count')
        for s in submissions:
            self.used.add((SESSION, s['client_id'], round_number, version))

    def verify_aggregate(self, submissions, claimed_ciphertexts, length):
        counts = [s['count'] for s in submissions]
        weights = np.asarray(counts, dtype=np.float64) / sum(counts)
        expected = UntrustedCoordinator.aggregate([s['ciphertexts'] for s in submissions], weights)
        if len(expected) != len(claimed_ciphertexts):
            return False, float('inf')
        reference = np.concatenate([self._he.decryptFrac(x) for x in expected])[:length]
        observed = np.concatenate([self._he.decryptFrac(x) for x in claimed_ciphertexts])[:length]
        deviation = float(np.max(np.abs(reference - observed)))
        return bool(np.isfinite(deviation) and deviation <= TOLERANCE), deviation


def main():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f'Missing checkpoint: {CHECKPOINT}')
    torch.manual_seed(SEED)
    model = HybridQNN()
    try:
        state = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    except TypeError:
        state = torch.load(CHECKPOINT, map_location='cpu')
    model.load_state_dict(state)
    vector, _ = flatten_state_dict(model.state_dict())
    length = len(vector)
    print(f'Loaded trained QNN: {length} parameters; checkpoint={CHECKPOINT}')
    print('NOTE: attack test uses synthetic client updates, NOT actual training updates.')

    he = Pyfhel()
    he.contextGen(scheme='CKKS', n=CKKS_POLY_MODULUS_DEGREE,
                  scale=2**CKKS_SCALE_BITS, qi_sizes=CKKS_QI_SIZES)
    he.keyGen()
    coordinator = UntrustedCoordinator()
    rng = np.random.default_rng(SEED)
    signers = {cid: ML_DSA_65.keygen() for cid in range(1, 6)}
    verifier = TrustedVerifier(he, {cid: keys[0] for cid, keys in signers.items()}, range(1, 6))
    submissions = []
    total_sign_seconds = 0.0
    total_bytes = 0
    for cid, count in enumerate(COUNTS, 1):
        # Different, bounded deterministic updates to make all four attacks observable.
        update = rng.normal(loc=(cid - 3) * 0.004, scale=0.012, size=length).astype(np.float64)
        encrypted = encrypt_vector(he, update)
        serialized = [x.to_bytes() for x in encrypted]
        msg = canonical_message(cid, 41, 40, count, serialized)
        start = time.perf_counter()
        signature = ML_DSA_65.sign(signers[cid][1], msg)
        total_sign_seconds += time.perf_counter() - start
        total_bytes += sum(map(len, serialized)) + len(signature)
        submissions.append(dict(client_id=cid, round=41, model_version=40,
                                count=count, ciphertexts=encrypted, serialized=serialized,
                                message=msg, signature=signature))
    verifier.validate_submissions(submissions, 41, 40)
    chunks = [s['ciphertexts'] for s in submissions]
    weights = np.array(COUNTS, dtype=np.float64) / sum(COUNTS)
    honest = coordinator.aggregate(chunks, weights)
    omitted = coordinator.aggregate(chunks[:-1], np.array(COUNTS[:-1]) / sum(COUNTS[:-1]))
    duplicated_counts = COUNTS + [COUNTS[0]]
    duplicated = coordinator.aggregate(chunks + [chunks[0]], np.array(duplicated_counts) / sum(duplicated_counts))
    equal_weights = coordinator.aggregate(chunks, [0.2] * 5)
    # Real prior aggregate constructed from a different set of synthetic updates.
    old_chunks = [encrypt_vector(he, rng.normal(loc=0.02, scale=0.012, size=length))
                  for _ in range(5)]
    stale = coordinator.aggregate(old_chunks, weights)
    cases = [('honest', honest, True), ('client_omission', omitted, False),
             ('duplicate_inclusion', duplicated, False),
             ('incorrect_equal_weights', equal_weights, False),
             ('stale_aggregate', stale, False)]
    rows = []
    print('\nCase                       Expected   Decision   Max deviation')
    for name, ciphertexts, should_accept in cases:
        start = time.perf_counter()
        accepted, deviation = verifier.verify_aggregate(submissions, ciphertexts, length)
        elapsed = time.perf_counter() - start
        passed = accepted == should_accept
        rows.append(dict(case=name, expected_accept=should_accept, accepted=accepted,
                         test_pass=passed, max_absolute_deviation=deviation,
                         verification_seconds=elapsed))
        print(f'{name:26s} {str(should_accept):9s} {str(accepted):9s} {deviation:.3e}  '
              f'{"PASS" if passed else "FAIL"}')
    with RESULTS.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'\nML-DSA signing time (5 clients): {total_sign_seconds:.3f}s')
    print(f'Ciphertexts + signatures: {total_bytes} bytes')
    print(f'Passed: {sum(r["test_pass"] for r in rows)}/{len(rows)}; saved {RESULTS}')
    if not all(r['test_pass'] for r in rows):
        raise SystemExit(1)


if __name__ == '__main__':
    main()

