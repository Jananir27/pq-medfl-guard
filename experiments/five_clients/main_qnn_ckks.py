"""Five-client hybrid QNN + CKKS encrypted FedAvg proof of concept.

Runs one round by default. This is a single-process research demonstration:
CKKSAggregator owns the secret key, so this is NOT a separated trust architecture.
No ML-DSA or malicious-server verification is performed here.
"""
import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'

import csv
import random
import time

import medmnist
import numpy as np
import torch
from medmnist import INFO
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from src.security.ckks_utils import CKKSAggregator
from client_qnn import QNNClient
from model_qnn import HybridQNN
from src.federated.model_utils import flatten_state_dict, restore_state_dict
from server import weighted_fedavg

SEED = 42
NUM_CLIENTS = 5
TRAIN_SAMPLES = 1000
VAL_SAMPLES = 200
BATCH_SIZE = 16
LOCAL_EPOCHS = 1
LEARNING_RATE = 0.003
ROUNDS = 1  # Smoke test first; increase only after verifying numerical accuracy.
DEVICE = torch.device('cpu')
MODEL_PATH = 'federated_qnn_ckks_smoketest.pt'
HISTORY_PATH = 'federated_qnn_ckks_smoketest_history.csv'


def evaluate(model, loader):
    model.eval()
    criterion = torch.nn.CrossEntropyLoss()
    loss_sum = correct = count = 0
    with torch.no_grad():
        for images, labels in loader:
            labels = labels.view(-1).long()
            predictions = model(images)
            n = labels.numel()
            loss_sum += criterion(predictions, labels).item() * n
            correct += (predictions.argmax(dim=1) == labels).sum().item()
            count += n
    return loss_sum / count, 100.0 * correct / count


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)

    dataset_class = getattr(medmnist, INFO['pathmnist']['python_class'])
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
    ])
    train_set = dataset_class(split='train', transform=transform, download=True)
    val_set = dataset_class(split='val', transform=transform, download=True)
    rng = np.random.default_rng(SEED)
    train_indices = rng.choice(len(train_set), TRAIN_SAMPLES, replace=False)
    val_indices = rng.choice(len(val_set), VAL_SAMPLES, replace=False)
    rng.shuffle(train_indices)

    clients = []
    for client_id, indices in enumerate(np.array_split(train_indices, NUM_CLIENTS), 1):
        loader = DataLoader(
            Subset(train_set, indices.tolist()), batch_size=BATCH_SIZE,
            shuffle=True, num_workers=0,
        )
        clients.append(QNNClient(
            client_id, loader, learning_rate=LEARNING_RATE,
            local_epochs=LOCAL_EPOCHS,
        ))
        print(f'Client {client_id}: {len(indices)} images', flush=True)

    val_loader = DataLoader(
        Subset(val_set, val_indices.tolist()),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
    )
    global_model = HybridQNN().to(DEVICE)
    ckks = CKKSAggregator()
    history = []
    print('CKKS QNN smoke test: encryption and decryption are simulated in one process.')

    for round_number in range(1, ROUNDS + 1):
        round_start = time.perf_counter()
        global_vector, metadata = flatten_state_dict(global_model.state_dict())
        results = []
        encrypted_updates = []
        encryption_seconds = 0.0
        communication_bytes = 0

        for client in clients:
            result = client.train(global_model, DEVICE)
            local_vector, local_metadata = flatten_state_dict(result['model_parameters'])
            if len(local_vector) != len(global_vector):
                raise ValueError('Client and global vectors have different lengths')
            update = local_vector - global_vector
            t = time.perf_counter()
            ciphertexts = ckks.encrypt_vector(update)
            encryption_seconds += time.perf_counter() - t
            communication_bytes += ckks.serialized_size(ciphertexts)
            results.append(result)
            encrypted_updates.append(ciphertexts)
            print(f"Round {round_number} client {result['client_id']}: "
                  f"loss={result['loss']:.4f}", flush=True)

        t = time.perf_counter()
        encrypted_average = ckks.aggregate_weighted(
            encrypted_updates, [r['number_of_samples'] for r in results]
        )
        aggregation_seconds = time.perf_counter() - t

        t = time.perf_counter()
        decrypted_update = ckks.decrypt_vector(encrypted_average, len(global_vector))
        decryption_seconds = time.perf_counter() - t
        secure_vector = global_vector + decrypted_update

        # Plaintext comparison is diagnostic only; never used to update the model.
        reference_state = weighted_fedavg(results)
        reference_vector, _ = flatten_state_dict(reference_state)
        max_error = float(np.max(np.abs(secure_vector - reference_vector)))
        mean_error = float(np.mean(np.abs(secure_vector - reference_vector)))
        if not np.all(np.isfinite(secure_vector)):
            raise RuntimeError('CKKS output contains non-finite parameters')

        global_model.load_state_dict(restore_state_dict(secure_vector, metadata))
        val_loss, val_accuracy = evaluate(global_model, val_loader)
        row = {
            'round': round_number,
            'val_loss': val_loss,
            'val_accuracy': val_accuracy,
            'ckks_max_absolute_error': max_error,
            'ckks_mean_absolute_error': mean_error,
            'encryption_seconds': encryption_seconds,
            'aggregation_seconds': aggregation_seconds,
            'decryption_seconds': decryption_seconds,
            'client_ciphertext_bytes': communication_bytes,
            'round_seconds': time.perf_counter() - round_start,
        }
        history.append(row)
        print(f'Round {round_number}: accuracy={val_accuracy:.2f}%, '
              f'loss={val_loss:.4f}, CKKS max error={max_error:.3e}, '
              f'ciphertext bytes={communication_bytes}', flush=True)

    torch.save(global_model.state_dict(), MODEL_PATH)
    with open(HISTORY_PATH, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    print(f'Saved: {MODEL_PATH} and {HISTORY_PATH}')


if __name__ == '__main__':
    main()

