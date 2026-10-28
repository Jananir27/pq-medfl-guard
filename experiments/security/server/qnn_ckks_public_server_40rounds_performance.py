"""Two real PathMNIST rounds with PUBLIC-ONLY CKKS server and trusted verifier.

Same-process role separation, not OS/process/network isolation. CKKS keys are
created only by the verifier; public context/key exported to client and server
Pyfhel instances. Ciphertext transport uses serialized bytes and independent
PyCtxt reconstruction, not shared key-bearing ciphertext objects.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
import csv
import argparse
import hashlib
import json
import random
import time
from pathlib import Path
import medmnist
import numpy as np
import torch
from medmnist import INFO
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from Pyfhel import Pyfhel, PyCtxt
from dilithium_py.ml_dsa import ML_DSA_65
from client_qnn import QNNClient
from model_qnn import HybridQNN
from src.federated.model_utils import flatten_state_dict, restore_state_dict
from config import CKKS_POLY_MODULUS_DEGREE, CKKS_QI_SIZES, CKKS_SCALE_BITS

SEED = 42
COUNTS = [100, 150, 200, 250, 300]
DEFAULT_ROUNDS = 40
SESSION = 'qnn-public-server-perf-v1'
DEFAULT_PREFIX = 'qnn_ckks_public_server_40rounds'
DEFAULT_CHECKPOINT = None  # Fresh initialization for a 40-round comparison

TOLERANCE = 2e-5


def public_he_from(verifier_he):
    """Import only CKKS context and public encryption key."""
    public_he = Pyfhel()
    public_he.from_bytes_context(verifier_he.to_bytes_context())
    public_he.from_bytes_public_key(verifier_he.to_bytes_public_key())
    return public_he


def unpack(he, serialized):
    return [PyCtxt(pyfhel=he, bytestring=b) for b in serialized]


def encrypt_vector(he, vector):
    slots = CKKS_POLY_MODULUS_DEGREE // 2
    return [he.encryptFrac(np.ascontiguousarray(vector[i:i+slots], dtype=np.float64))
            for i in range(0, len(vector), slots)]


def digest_chunks(chunks):
    h = hashlib.sha256()
    for blob in chunks:
        h.update(len(blob).to_bytes(8, 'big'))
        h.update(blob)
    return h.hexdigest()


def signed_message(cid, rnd, version, count, chunks):
    obj = dict(session=SESSION, client_id=cid, round=rnd,
               model_version=version, sample_count=count,
               ciphertext_sha256=digest_chunks(chunks))
    return json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()


def aggregate(he, ciphertext_groups, weights):
    if not ciphertext_groups or len(ciphertext_groups) != len(weights):
        raise ValueError('Invalid aggregation input')
    groups = [unpack(he, group) for group in ciphertext_groups]
    if len(set(map(len, groups))) != 1:
        raise ValueError('Mismatched ciphertext chunks')
    result = []
    for j in range(len(groups[0])):
        # Start from first weighted ciphertext, never integer zero.
        value = groups[0][j] * float(weights[0])
        for group, weight in zip(groups[1:], weights[1:]):
            value = value + (group[j] * float(weight))
        result.append(value.to_bytes())
    return result


def decrypt(he, blobs, length):
    return np.concatenate([np.asarray(he.decryptFrac(ct)) for ct in unpack(he, blobs)])[:length]


def evaluate(model, loader):
    model.eval()
    loss_sum = correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            labels = y.view(-1).long()
            logits = model(x)
            n = len(labels)
            loss_sum += torch.nn.functional.cross_entropy(logits, labels).item() * n
            correct += (logits.argmax(1) == labels).sum().item()
            total += n
    return loss_sum / total, 100 * correct / total


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class PublicOnlyServer:
    def __init__(self, context_bytes, public_key_bytes):
        self.he = Pyfhel()
        self.he.from_bytes_context(context_bytes)
        self.he.from_bytes_public_key(public_key_bytes)

    def aggregate(self, submissions, weights):
        return aggregate(self.he, [s['serialized'] for s in submissions], weights)


class TrustedVerifier:
    def __init__(self, he, public_keys):
        self.he = he
        self.public_keys = public_keys
        self.seen = set()

    def authenticate(self, submissions, rnd, version):
        if len(submissions) != len(COUNTS) or {s['client_id'] for s in submissions} != set(range(1, 6)):
            raise ValueError('Missing or duplicate clients')
        for s in submissions:
            cid = s['client_id']
            if (s['round'], s['model_version'], s['count']) != (rnd, version, COUNTS[cid-1]):
                raise ValueError('Unexpected round/version/sample count')
            key = (SESSION, cid, rnd, version)
            if key in self.seen:
                raise ValueError('Replay of signed submission')
            expected = signed_message(cid, rnd, version, s['count'], s['serialized'])
            if s['message'] != expected or not ML_DSA_65.verify(self.public_keys[cid], expected, s['signature']):
                raise ValueError('Signature or ciphertext bytes invalid')
        self.seen.update((SESSION, s['client_id'], rnd, version) for s in submissions)

    def verify(self, trusted_submissions, candidate, length):
        # Trusted submissions arrive through a channel independent of the server.
        weights = np.asarray(COUNTS, dtype=np.float64) / sum(COUNTS)
        expected = aggregate(self.he, [s['serialized'] for s in trusted_submissions], weights)
        if len(expected) != len(candidate):
            return False, float('inf')
        reference = decrypt(self.he, expected, length)
        observed = decrypt(self.he, candidate, length)
        deviation = float(np.max(np.abs(reference - observed)))
        return bool(np.isfinite(deviation) and deviation <= TOLERANCE), deviation


def main():
    parser = argparse.ArgumentParser(description='Public-only CKKS QNN secure training with detailed performance logging')
    parser.add_argument('--rounds', type=int, default=DEFAULT_ROUNDS)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT,
                        help='Optional initial model; omitted means fresh 40-round training')
    parser.add_argument('--prefix', default=DEFAULT_PREFIX)
    parser.add_argument('--skip-attacks', action='store_true',
                        help='Only verify honest aggregation, skip malicious candidates')
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error('--rounds must be >= 1')
    if args.checkpoint is not None and not args.checkpoint.exists():
        raise FileNotFoundError(args.checkpoint)
    results = Path(args.prefix + '_attacks.csv')
    history_path = Path(args.prefix + '_history.csv')
    output_model = Path(args.prefix + '_verified.pt')
    client_metrics_path = Path(args.prefix + '_clients.csv')
    print(f'Experiment: rounds={args.rounds}, initial_checkpoint={args.checkpoint or "fresh"}, prefix={args.prefix}', flush=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    rng = np.random.default_rng(SEED)

    # Key-holder generates secret key. Server and clients import PUBLIC material only.
    verifier_he = Pyfhel()
    verifier_he.contextGen(scheme='CKKS', n=CKKS_POLY_MODULUS_DEGREE,
                           scale=2**CKKS_SCALE_BITS, qi_sizes=CKKS_QI_SIZES)
    verifier_he.keyGen()
    ctx = verifier_he.to_bytes_context()
    pk = verifier_he.to_bytes_public_key()
    server = PublicOnlyServer(ctx, pk)
    client_he = public_he_from(verifier_he)
    print('Key separation: verifier generated secret; server and client imported only context + public key.', flush=True)
    # Never attempt decryption with public-only Pyfhel: some native builds
    # segfault instead of raising an exception when the secret key is absent.
    # Key separation here is established by construction: PublicOnlyServer
    # imports only serialized context and public key, never the secret key.
    # Positive interoperability check: public-only client encrypts, trusted
    # verifier (the sole secret-key holder) decrypts the transported bytes.
    probe = client_he.encryptFrac(np.array([0.125], dtype=np.float64))
    recovered = decrypt(verifier_he, [probe.to_bytes()], 1)
    if not np.allclose(recovered, [0.125], atol=1e-5, rtol=0):
        raise RuntimeError('Public-key encryption / verifier decryption failed')
    print('PASS: public-only client encryption and verifier decryption work.', flush=True)
    print('Key separation by construction: server imported context + public key only; '
          'server decryption was deliberately not attempted.', flush=True)

    signer_keys = {cid: ML_DSA_65.keygen() for cid in range(1, 6)}
    verifier = TrustedVerifier(verifier_he, {cid: kp[0] for cid, kp in signer_keys.items()})
    ds_class = getattr(medmnist, INFO['pathmnist']['python_class'])
    transform = transforms.Compose([transforms.ToTensor(),
                                    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)])
    train_ds = ds_class(split='train', transform=transform, download=True)
    val_ds = ds_class(split='val', transform=transform, download=True)
    train_ids = rng.choice(len(train_ds), sum(COUNTS), replace=False)
    rng.shuffle(train_ids)
    val_ids = rng.choice(len(val_ds), 200, replace=False)
    val_loader = DataLoader(Subset(val_ds, val_ids.tolist()), batch_size=16)
    clients = []
    start = 0
    for cid, count in enumerate(COUNTS, 1):
        loader = DataLoader(Subset(train_ds, train_ids[start:start+count].tolist()),
                            batch_size=16, shuffle=True, num_workers=0)
        start += count
        clients.append(QNNClient(cid, loader, learning_rate=0.003, local_epochs=1))
        print(f'Client {cid}: {count} real PathMNIST samples', flush=True)

    model = HybridQNN()
    if args.checkpoint is not None:
        try:
            state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        except TypeError:
            state = torch.load(args.checkpoint, map_location='cpu')
        model.load_state_dict(state)
        print(f'Loaded checkpoint: {args.checkpoint}', flush=True)
    else:
        print('Starting from a fresh QNN initialization.', flush=True)
    attacks = []
    history = []
    client_metrics = []
    previous_honest = None
    for rnd in range(1, args.rounds + 1):
        t0 = time.perf_counter()
        global_vec, metadata = flatten_state_dict(model.state_dict())
        submissions = []
        enc_time = sign_time = train_time = serialize_time = 0.0
        bytes_sent = 0
        for cid, (client, count) in enumerate(zip(clients, COUNTS), 1):
            tc = time.perf_counter()
            trained = client.train(model, torch.device('cpu'))
            client_train_s = time.perf_counter() - tc
            train_time += client_train_s
            if trained['client_id'] != cid or trained['number_of_samples'] != count:
                raise RuntimeError('Unexpected client metadata')
            local_vec, _ = flatten_state_dict(trained['model_parameters'])
            t = time.perf_counter()
            ciphertexts = encrypt_vector(client_he, np.asarray(local_vec-global_vec, dtype=np.float64))
            client_enc_s = time.perf_counter()-t
            enc_time += client_enc_s
            t = time.perf_counter()
            serialized = [c.to_bytes() for c in ciphertexts]
            client_ser_s = time.perf_counter()-t
            serialize_time += client_ser_s
            message = signed_message(cid, rnd, rnd-1, count, serialized)
            t = time.perf_counter()
            signature = ML_DSA_65.sign(signer_keys[cid][1], message)
            client_sign_s = time.perf_counter()-t
            sign_time += client_sign_s
            client_bytes = sum(map(len, serialized)) + len(signature) + len(message)
            bytes_sent += client_bytes
            client_metrics.append(dict(round=rnd, client_id=cid, samples=count,
                                       train_seconds=client_train_s, encryption_seconds=client_enc_s,
                                       serialization_seconds=client_ser_s, signing_seconds=client_sign_s,
                                       ciphertext_chunks=len(serialized),
                                       ciphertext_bytes=sum(map(len, serialized)),
                                       signature_bytes=len(signature), signed_message_bytes=len(message),
                                       total_transmitted_bytes=client_bytes,
                                       training_loss=trained['loss']))
            submissions.append(dict(client_id=cid, round=rnd, model_version=rnd-1,
                                    count=count, serialized=serialized,
                                    message=message, signature=signature))
            print(f'Round {rnd}/{args.rounds} client {cid}: loss={trained["loss"]:.4f}', flush=True)

        # Assumption: verifier has complete submissions independently of server.
        t = time.perf_counter()
        verifier.authenticate(submissions, rnd, rnd-1)
        auth_time = time.perf_counter()-t
        weights = np.asarray(COUNTS, dtype=np.float64)/sum(COUNTS)
        t = time.perf_counter()
        honest = server.aggregate(submissions, weights)
        aggregation_seconds = time.perf_counter() - t
        cases = [('honest', honest, True)]
        attack_construction_seconds = 0.0
        if not args.skip_attacks:
            t = time.perf_counter()
            omitted = server.aggregate(submissions[:-1], np.asarray(COUNTS[:-1])/sum(COUNTS[:-1]))
            dup = submissions+[submissions[0]]
            dup_counts = COUNTS+[COUNTS[0]]
            duplicate = server.aggregate(dup, np.asarray(dup_counts)/sum(dup_counts))
            equal = server.aggregate(submissions, [0.2]*5)
            cases += [('client_omission', omitted, False),
                      ('duplicate_inclusion', duplicate, False),
                      ('incorrect_equal_weights', equal, False)]
            if previous_honest is not None:
                cases.append(('stale_aggregate', previous_honest, False))
            else:
                print('Round 1: stale replay deferred.', flush=True)
            attack_construction_seconds = time.perf_counter() - t
        verification_seconds = 0.0
        honest_verification_seconds = 0.0
        for name, candidate, should_accept in cases:
            tv = time.perf_counter()
            accepted, deviation = verifier.verify(submissions, candidate, len(global_vec))
            elapsed_verify = time.perf_counter() - tv
            verification_seconds += elapsed_verify
            if name == 'honest':
                honest_verification_seconds = elapsed_verify
            passed = accepted == should_accept
            attacks.append(dict(round=rnd, case=name, expected_accept=should_accept,
                                accepted=accepted, passed=passed,
                                max_absolute_deviation=deviation,
                                verification_seconds=elapsed_verify))
            print(f'Round {rnd} {name:25s} expected={should_accept!s:5s} '
                  f'accepted={accepted!s:5s} deviation={deviation:.3e} '
                  f'{"PASS" if passed else "FAIL"}', flush=True)
        write_csv(results, attacks)
        if not all(x['passed'] for x in attacks):
            raise RuntimeError('Security test failure; model not updated')
        td = time.perf_counter()
        update = decrypt(verifier_he, honest, len(global_vec))
        decryption_seconds = time.perf_counter() - td
        if not np.all(np.isfinite(update)):
            raise RuntimeError('Nonfinite update')
        model.load_state_dict(restore_state_dict(global_vec+update, metadata))
        te = time.perf_counter()
        loss, accuracy = evaluate(model, val_loader)
        evaluation_seconds = time.perf_counter() - te
        round_seconds = time.perf_counter() - t0
        history.append(dict(round=rnd, val_loss=loss, val_accuracy=accuracy,
                            client_training_seconds=train_time,
                            encryption_seconds=enc_time,
                            serialization_seconds=serialize_time,
                            signing_seconds=sign_time,
                            signature_verification_seconds=auth_time,
                            honest_server_aggregation_seconds=aggregation_seconds,
                            honest_verifier_seconds=honest_verification_seconds,
                            decryption_seconds=decryption_seconds,
                            evaluation_seconds=evaluation_seconds,
                            attack_construction_seconds=attack_construction_seconds,
                            all_candidates_verification_seconds=verification_seconds,
                            ciphertext_signature_message_bytes=bytes_sent,
                            ciphertext_signature_message_mib=bytes_sent/1048576,
                            round_seconds=round_seconds,
                            honest_crypto_seconds=enc_time+serialize_time+sign_time+auth_time+
                                                  aggregation_seconds+honest_verification_seconds+decryption_seconds))
        write_csv(history_path, history)
        write_csv(client_metrics_path, client_metrics)
        torch.save(model.state_dict(), output_model)
        previous_honest = honest
        print(f'Round {rnd}: val_accuracy={accuracy:.2f}% val_loss={loss:.4f} '
              f'train={train_time:.3f}s encrypt={enc_time:.3f}s '
              f'sign={sign_time:.3f}s verify_sig={auth_time:.3f}s '
              f'aggregate={aggregation_seconds:.3f}s '
              f'verify_honest={honest_verification_seconds:.3f}s '
              f'decrypt={decryption_seconds:.3f}s '
              f'round={round_seconds:.3f}s payload={bytes_sent/1048576:.2f}MiB',
              flush=True)
    print(f'Attack tests passed: {sum(x["passed"] for x in attacks)}/{len(attacks)}', flush=True)
    print(f'Saved: {results}, {history_path}, {client_metrics_path}, {output_model}', flush=True)
    if history:
        for key in ('client_training_seconds', 'encryption_seconds', 'signing_seconds',
                    'signature_verification_seconds', 'honest_server_aggregation_seconds',
                    'honest_verifier_seconds', 'decryption_seconds', 'round_seconds'):
            print(f'Mean {key}: {np.mean([r[key] for r in history]):.4f}s', flush=True)
    print('LIMITATION: roles share one Python process; independent trusted roster assumed.', flush=True)
    if not all(x['passed'] for x in attacks):
        raise SystemExit(1)

if __name__ == '__main__':
    main()

