"""Two real PathMNIST QNN federated rounds with signed CKKS aggregation.

Security research prototype: all roles execute in one process. The coordinator
object does not hold a CKKS secret key, but the trusted verifier does. A trusted,
complete roster of signed client submissions is assumed. Malicious candidate
aggregates are evaluated but never applied to the global model.

Run in ~/medical_fl alongside existing project modules. No old checkpoints are
modified. This script starts from the trained 40-round CKKS checkpoint.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')

import csv
import random
import time
from pathlib import Path

import medmnist
import numpy as np
import torch
from medmnist import INFO
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from dilithium_py.ml_dsa import ML_DSA_65
from Pyfhel import Pyfhel

from client_qnn import QNNClient
from model_qnn import HybridQNN
from src.federated.model_utils import flatten_state_dict, restore_state_dict
from config import CKKS_POLY_MODULUS_DEGREE, CKKS_QI_SIZES, CKKS_SCALE_BITS
from qnn_ckks_mldsa_attack_test_fixed import (
    UntrustedCoordinator, TrustedVerifier, canonical_message, encrypt_vector,
)

SEED = 42
COUNTS = [100, 150, 200, 250, 300]  # unequal counts expose equal-weight attacks
ROUNDS = 2
BATCH_SIZE = 16
LR = 0.003
CHECKPOINT = Path('federated_qnn_ckks_40rounds_ckks.pt')
RESULTS = Path('qnn_ckks_mldsa_real_2rounds_attacks.csv')
HISTORY = Path('qnn_ckks_mldsa_real_2rounds_history.csv')
OUTPUT_MODEL = Path('qnn_ckks_mldsa_real_2rounds_verified.pt')


def decrypt_vector(he, chunks, length):
    return np.concatenate([np.asarray(he.decryptFrac(c)) for c in chunks])[:length]


def evaluate(model, loader):
    model.eval()
    criterion = torch.nn.CrossEntropyLoss()
    total_loss = correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            labels = y.view(-1).long()
            logits = model(x)
            n = len(labels)
            total_loss += criterion(logits, labels).item() * n
            correct += (logits.argmax(1) == labels).sum().item()
            total += n
    return total_loss / total, 100 * correct / total


def save_csv(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def main():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f'Missing checkpoint: {CHECKPOINT}')
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    rng = np.random.default_rng(SEED)

    ds_class = getattr(medmnist, INFO['pathmnist']['python_class'])
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
    ])
    train_ds = ds_class(split='train', transform=transform, download=True)
    val_ds = ds_class(split='val', transform=transform, download=True)
    train_ids = rng.choice(len(train_ds), sum(COUNTS), replace=False)
    rng.shuffle(train_ids)
    val_ids = rng.choice(len(val_ds), 200, replace=False)
    val_loader = DataLoader(Subset(val_ds, val_ids.tolist()), batch_size=BATCH_SIZE)

    clients = []
    start = 0
    for cid, count in enumerate(COUNTS, 1):
        indices = train_ids[start:start + count].tolist()
        start += count
        loader = DataLoader(Subset(train_ds, indices), batch_size=BATCH_SIZE,
                            shuffle=True, num_workers=0)
        clients.append(QNNClient(cid, loader, learning_rate=LR, local_epochs=1))
        print(f'Client {cid}: {count} REAL PathMNIST training images', flush=True)

    model = HybridQNN()
    try:
        state = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    except TypeError:
        state = torch.load(CHECKPOINT, map_location='cpu')
    model.load_state_dict(state)
    print(f'Starting from existing trained checkpoint: {CHECKPOINT}', flush=True)

    # Only verifier holds the secret key; coordinator receives ciphertext objects.
    he = Pyfhel()
    he.contextGen(scheme='CKKS', n=CKKS_POLY_MODULUS_DEGREE,
                  scale=2**CKKS_SCALE_BITS, qi_sizes=CKKS_QI_SIZES)
    he.keyGen()
    coordinator = UntrustedCoordinator()
    signers = {cid: ML_DSA_65.keygen() for cid in range(1, 6)}
    verifier = TrustedVerifier(he, {cid: kp[0] for cid, kp in signers.items()},
                               expected_ids=range(1, 6))

    history = []
    attack_rows = []
    previous_honest = None
    for rnd in range(1, ROUNDS + 1):
        round_start = time.perf_counter()
        global_vec, metadata = flatten_state_dict(model.state_dict())
        submissions = []
        encryption_time = signing_time = 0.0
        bytes_sent = 0
        for expected_cid, (client, count) in enumerate(zip(clients, COUNTS), 1):
            result = client.train(model, torch.device('cpu'))
            local_vec, _ = flatten_state_dict(result['model_parameters'])
            update = np.asarray(local_vec - global_vec, dtype=np.float64)
            t = time.perf_counter()
            ciphertexts = encrypt_vector(he, update)
            encryption_time += time.perf_counter() - t
            serialized = [c.to_bytes() for c in ciphertexts]
            cid = result['client_id']
            if cid != expected_cid or result['number_of_samples'] != count:
                raise RuntimeError(f'Unexpected client identity/count: {cid}')
            msg = canonical_message(cid, rnd, rnd - 1, count, serialized)
            t = time.perf_counter()
            signature = ML_DSA_65.sign(signers[cid][1], msg)
            signing_time += time.perf_counter() - t
            bytes_sent += sum(map(len, serialized)) + len(signature)
            submissions.append(dict(client_id=cid, round=rnd,
                                    model_version=rnd - 1, count=count,
                                    ciphertexts=ciphertexts, serialized=serialized,
                                    message=msg, signature=signature))
            print(f'Round {rnd}/{ROUNDS} client {cid}: real loss={result["loss"]:.4f}',
                  flush=True)

        # Trusted verifier receives the complete authenticated roster directly
        # (not merely a list supplied by the potentially malicious coordinator).
        t = time.perf_counter()
        verifier.validate_submissions(submissions, rnd, rnd - 1)
        auth_seconds = time.perf_counter() - t
        chunks = [s['ciphertexts'] for s in submissions]
        weights = np.asarray(COUNTS, dtype=np.float64) / sum(COUNTS)
        honest = coordinator.aggregate(chunks, weights)
        omitted = coordinator.aggregate(chunks[:-1],
                                        np.asarray(COUNTS[:-1]) / sum(COUNTS[:-1]))
        duplicate_counts = COUNTS + [COUNTS[0]]
        duplicated = coordinator.aggregate(chunks + [chunks[0]],
                                           np.asarray(duplicate_counts) / sum(duplicate_counts))
        wrong_weights = coordinator.aggregate(chunks, [1 / len(COUNTS)] * len(COUNTS))
        cases = [('honest', honest, True), ('client_omission', omitted, False),
                 ('duplicate_inclusion', duplicated, False),
                 ('incorrect_equal_weights', wrong_weights, False)]
        if previous_honest is not None:
            cases.append(('stale_aggregate', previous_honest, False))
        else:
            print('Round 1: stale replay deferred until a prior REAL round exists.', flush=True)

        accepted_honest = False
        for name, candidate, expected_accept in cases:
            t = time.perf_counter()
            accepted, deviation = verifier.verify_aggregate(submissions, candidate,
                                                             len(global_vec))
            verify_seconds = time.perf_counter() - t
            passed = accepted == expected_accept
            attack_rows.append(dict(round=rnd, case=name,
                                    expected_accept=expected_accept, accepted=accepted,
                                    test_pass=passed, max_absolute_deviation=deviation,
                                    verification_seconds=verify_seconds))
            print(f'Round {rnd} {name:25s} expected={expected_accept!s:5s} '
                  f'accepted={accepted!s:5s} deviation={deviation:.3e} '
                  f'{"PASS" if passed else "FAIL"}', flush=True)
            if name == 'honest':
                accepted_honest = accepted
        save_csv(RESULTS, attack_rows)
        if not all(row['test_pass'] for row in attack_rows) or not accepted_honest:
            raise RuntimeError('Security test failed; global model NOT updated')

        # Only an approved honest aggregate updates the QNN.
        decrypted = decrypt_vector(he, honest, len(global_vec))
        if not np.all(np.isfinite(decrypted)):
            raise RuntimeError('Non-finite CKKS aggregate')
        model.load_state_dict(restore_state_dict(global_vec + decrypted, metadata))
        val_loss, val_accuracy = evaluate(model, val_loader)
        history.append(dict(round=rnd, val_loss=val_loss, val_accuracy=val_accuracy,
                            encryption_seconds=encryption_time,
                            signing_seconds=signing_time,
                            authentication_seconds=auth_seconds,
                            client_ciphertext_signature_bytes=bytes_sent,
                            round_seconds=time.perf_counter() - round_start))
        save_csv(HISTORY, history)
        torch.save(model.state_dict(), OUTPUT_MODEL)
        previous_honest = honest
        print(f'Round {rnd}: val_accuracy={val_accuracy:.2f}% '
              f'val_loss={val_loss:.4f} all tested attacks rejected', flush=True)

    print(f'Completed {ROUNDS} real QNN rounds.', flush=True)
    print(f'Attack tests passed: {sum(r["test_pass"] for r in attack_rows)}/{len(attack_rows)}', flush=True)
    print(f'Saved: {RESULTS}, {HISTORY}, {OUTPUT_MODEL}', flush=True)
    print('LIMITATION: single-process trusted-verifier simulation, not distributed trust isolation.')


if __name__ == '__main__':
    main()

