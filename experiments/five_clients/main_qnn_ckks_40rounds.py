"""40-round, five-client PathMNIST QNN: paired plaintext vs CKKS FedAvg.

Single-process proof of concept. CKKS secret key remains in this process;
not a separated-trust deployment. No authentication or server verification.
"""
import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'

import copy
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
ROUNDS = 40
DEVICE = torch.device('cpu')
PREFIX = 'federated_qnn_ckks_40rounds'
HISTORY_PATH = PREFIX + '_history.csv'
CKKS_MODEL_PATH = PREFIX + '_ckks.pt'
PLAIN_MODEL_PATH = PREFIX + '_plaintext.pt'


def evaluate(model, loader):
    model.eval()
    criterion = torch.nn.CrossEntropyLoss()
    loss_sum = correct = count = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.view(-1).long().to(DEVICE)
            predictions = model(images)
            n = labels.numel()
            loss_sum += criterion(predictions, labels).item() * n
            correct += (predictions.argmax(dim=1) == labels).sum().item()
            count += n
    return loss_sum / count, 100.0 * correct / count


def save_progress(rows, encrypted_model, plaintext_model):
    temp_csv = HISTORY_PATH + '.tmp'
    with open(temp_csv, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp_csv, HISTORY_PATH)
    # Keep round-specific files so an interruption cannot erase the prior round.
    round_number = rows[-1]['round']
    torch.save(encrypted_model.state_dict(), f'{PREFIX}_ckks_round{round_number:02d}.pt')
    torch.save(plaintext_model.state_dict(), f'{PREFIX}_plaintext_round{round_number:02d}.pt')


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

    encrypted_model = HybridQNN().to(DEVICE)
    plaintext_model = copy.deepcopy(encrypted_model)
    ckks = CKKSAggregator()
    rows = []
    print('Paired 40-round comparison: plaintext FedAvg vs CKKS FedAvg', flush=True)
    print('Secret key is held in the same process; not a distributed privacy deployment.', flush=True)

    for round_number in range(1, ROUNDS + 1):
        round_start = time.perf_counter()
        global_vector, metadata = flatten_state_dict(encrypted_model.state_dict())
        ckks_results = []
        plain_results = []
        encrypted_updates = []
        encryption_seconds = 0.0
        ciphertext_bytes = 0
        ckks_train_seconds = 0.0
        plain_train_seconds = 0.0

        for client in clients:
            # Pair the same stochastic minibatch ordering/initial RNG state for
            # each branch. Model states may diverge after the first round.
            before_rng = torch.get_rng_state().clone()
            start = time.perf_counter()
            ckks_result = client.train(encrypted_model, DEVICE)
            ckks_train_seconds += time.perf_counter() - start
            after_rng = torch.get_rng_state().clone()

            torch.set_rng_state(before_rng)
            start = time.perf_counter()
            plain_result = client.train(plaintext_model, DEVICE)
            plain_train_seconds += time.perf_counter() - start
            torch.set_rng_state(after_rng)

            local_vector, _ = flatten_state_dict(ckks_result['model_parameters'])
            if len(local_vector) != len(global_vector):
                raise ValueError('Client and global parameter vectors differ in length')
            update = np.asarray(local_vector - global_vector, dtype=np.float64)
            start = time.perf_counter()
            chunks = ckks.encrypt_vector(update)
            encryption_seconds += time.perf_counter() - start
            ciphertext_bytes += ckks.serialized_size(chunks)
            encrypted_updates.append(chunks)
            ckks_results.append(ckks_result)
            plain_results.append(plain_result)
            print(f'Round {round_number}/{ROUNDS}, client {ckks_result["client_id"]}: '
                  f'CKKS loss={ckks_result["loss"]:.4f}, '
                  f'plain loss={plain_result["loss"]:.4f}', flush=True)

        start = time.perf_counter()
        encrypted_average = ckks.aggregate_weighted(
            encrypted_updates, [r['number_of_samples'] for r in ckks_results]
        )
        aggregation_seconds = time.perf_counter() - start

        start = time.perf_counter()
        decrypted_update = ckks.decrypt_vector(encrypted_average, len(global_vector))
        decryption_seconds = time.perf_counter() - start
        secure_vector = global_vector + decrypted_update
        if not np.all(np.isfinite(secure_vector)):
            raise RuntimeError('CKKS returned non-finite parameters')

        # Same-round plaintext reference for CKKS numerical error only.
        reference_state = weighted_fedavg(ckks_results)
        reference_vector, _ = flatten_state_dict(reference_state)
        max_error = float(np.max(np.abs(secure_vector - reference_vector)))
        mean_error = float(np.mean(np.abs(secure_vector - reference_vector)))

        encrypted_model.load_state_dict(restore_state_dict(secure_vector, metadata))
        plaintext_model.load_state_dict(weighted_fedavg(plain_results))
        ckks_loss, ckks_accuracy = evaluate(encrypted_model, val_loader)
        plain_loss, plain_accuracy = evaluate(plaintext_model, val_loader)

        row = {
            'round': round_number,
            'ckks_val_loss': ckks_loss,
            'ckks_val_accuracy': ckks_accuracy,
            'plaintext_val_loss': plain_loss,
            'plaintext_val_accuracy': plain_accuracy,
            'accuracy_difference_pp': ckks_accuracy - plain_accuracy,
            'ckks_max_absolute_error': max_error,
            'ckks_mean_absolute_error': mean_error,
            'ckks_training_seconds': ckks_train_seconds,
            'plaintext_training_seconds': plain_train_seconds,
            'encryption_seconds': encryption_seconds,
            'aggregation_seconds': aggregation_seconds,
            'decryption_seconds': decryption_seconds,
            'client_ciphertext_bytes': ciphertext_bytes,
            'round_seconds': time.perf_counter() - round_start,
        }
        rows.append(row)
        save_progress(rows, encrypted_model, plaintext_model)
        print(f'Round {round_number}: CKKS={ckks_accuracy:.2f}% '
              f'plain={plain_accuracy:.2f}% '
              f'max_error={max_error:.3e} '
              f'round_time={row["round_seconds"]:.1f}s', flush=True)

    torch.save(encrypted_model.state_dict(), CKKS_MODEL_PATH)
    torch.save(plaintext_model.state_dict(), PLAIN_MODEL_PATH)
    print(f'Completed {ROUNDS} rounds. History: {HISTORY_PATH}', flush=True)
    print(f'CKKS model: {CKKS_MODEL_PATH}', flush=True)
    print(f'Plaintext model: {PLAIN_MODEL_PATH}', flush=True)


if __name__ == '__main__':
    main()

