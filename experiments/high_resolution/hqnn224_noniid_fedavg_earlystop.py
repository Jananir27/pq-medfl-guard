#!/usr/bin/env python3
"""Native HQNN-224 FedAvg with reproducible Dirichlet non-IID clients and round early stopping.

Experiment design:
- PathMNIST size=224; no image resizing (CNN contains learned-feature pooling).
- A fixed 1,000-image training subset and fixed 200-image validation subset.
- 5 Dirichlet class-skew conditions: alpha in {0.1, 0.5, 1, 10, 100}.
- 5 clients; variable client sizes under standard label-wise Dirichlet sampling.
- Sample-count weighted FedAvg; fixed class partitions across model seeds.
- Early stopping based ONLY on validation macro-F1, not the test split.
- Never overwrite existing experiment output folders.
"""

import argparse
import csv
import json
import random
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

ALPHAS = (0.1, 0.5, 1.0, 10.0, 100.0)
N_CLIENTS = 5
N_CLASSES = 9
TRAIN_SIZE = 1000
VAL_SIZE = 200
DATA_SEED = 42
PARTITION_SEED = 1042


def alpha_name(alpha):
    return str(int(alpha)) if float(alpha).is_integer() else str(alpha)


def dirichlet_partition(selected, labels, alpha, min_client_size=20):
    """Class-wise Dirichlet split, with fixed RNG across model seeds.

    Reject partitions with clients below min_client_size. This rejection
    changes the unconditional Dirichlet distribution and must be reported.
    Client sizes are allowed to differ; FedAvg weights by actual size.
    """
    seed = PARTITION_SEED + ALPHAS.index(float(alpha)) * 1000
    rng = np.random.default_rng(seed)
    selected = np.asarray(selected, dtype=np.int64)
    labels = np.asarray(labels).reshape(-1)
    for attempt in range(1, 2001):
        clients = [[] for _ in range(N_CLIENTS)]
        for c in range(N_CLASSES):
            indices = selected[labels[selected] == c].copy()
            rng.shuffle(indices)
            if len(indices) == 0:
                continue
            proportions = rng.dirichlet(np.full(N_CLIENTS, alpha))
            sizes = rng.multinomial(len(indices), proportions)
            offsets = np.cumsum(sizes)[:-1]
            for k, chunk in enumerate(np.split(indices, offsets)):
                clients[k].extend(int(i) for i in chunk)
        sizes = [len(x) for x in clients]
        if min(sizes) >= min_client_size:
            for x in clients:
                rng.shuffle(x)
            flattened = [idx for x in clients for idx in x]
            assert len(flattened) == len(selected)
            assert len(set(flattened)) == len(flattened)
            assert set(flattened) == set(selected.tolist())
            return clients, attempt, seed
    raise RuntimeError(
        f'Failed to form a partition with >= {min_client_size} images per client '
        f'after 2000 attempts for alpha={alpha}'
    )


def check_device_and_model(model):
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if num_params != 4601:
        raise RuntimeError(f'Unexpected architecture: {num_params} parameters, expected 4601')


def snapshot(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def weighted_fedavg(states, weights):
    total = sum(weights)
    out = {}
    for key in states[0]:
        if not torch.is_floating_point(states[0][key]):
            raise RuntimeError(f'Non-floating state tensor not supported: {key}')
        out[key] = sum(
            state[key].to(torch.float64) * (count / total)
            for state, count in zip(states, weights)
        ).to(states[0][key].dtype)
    return out


def evaluate(model, val_loader, criterion):
    model.eval()
    targets, predictions = [], []
    loss_sum = 0.0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            labels = labels.reshape(-1).long()
            logits = model(images)
            loss_sum += nn.functional.cross_entropy(
                logits, labels, reduction='sum'
            ).item()
            predictions.extend(logits.argmax(1).tolist())
            targets.extend(labels.tolist())
            total += len(labels)
    return {
        'val_accuracy': float(accuracy_score(targets, predictions)),
        'val_macro_f1': float(f1_score(
            targets, predictions, labels=list(range(N_CLASSES)),
            average='macro', zero_division=0
        )),
        'val_loss': float(loss_sum / total),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--alpha', type=float, choices=ALPHAS, required=True)
    parser.add_argument('--max-rounds', type=int, default=300)
    parser.add_argument('--min-rounds', type=int, default=50)
    parser.add_argument('--patience', type=int, default=40)
    parser.add_argument('--min-delta', type=float, default=0.001)
    parser.add_argument('--local-epochs', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--min-client-size', type=int, default=20)
    parser.add_argument('--partition-only', action='store_true')
    parser.add_argument('--data-root', default=None)
    args = parser.parse_args()
    if not (0 < args.min_rounds <= args.max_rounds):
        parser.error('require 0 < min-rounds <= max-rounds')
    if args.patience < 1 or args.min_delta < 0:
        parser.error('require patience >= 1 and min-delta >= 0')
    if DATA_FLAG != 'pathmnist':
        raise SystemExit('Expected DATA_FLAG=pathmnist')

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True, warn_only=True)

    preprocessing = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    cls = getattr(medmnist, INFO[DATA_FLAG]['python_class'])
    ds_args = dict(size=224, transform=preprocessing, mmap_mode='r', download=True)
    if args.data_root:
        ds_args['root'] = args.data_root
    train_dataset = cls(split='train', **ds_args)
    val_dataset = cls(split='val', **ds_args)
    if tuple(train_dataset.imgs.shape[1:3]) != (224, 224):
        raise RuntimeError('PathMNIST source is not 224x224')

    # Exactly the selection procedure used for prior centralized and FL runs.
    subset_rng = np.random.default_rng(DATA_SEED)
    train_indices = subset_rng.choice(len(train_dataset), TRAIN_SIZE, replace=False).tolist()
    val_indices = subset_rng.choice(len(val_dataset), VAL_SIZE, replace=False).tolist()
    labels = np.asarray(train_dataset.labels).reshape(-1)
    clients, attempts, partition_seed = dirichlet_partition(
        train_indices, labels, args.alpha, min_client_size=args.min_client_size
    )
    counts = [len(c) for c in clients]
    class_counts = np.zeros((N_CLIENTS, N_CLASSES), dtype=int)
    for k, indices in enumerate(clients):
        class_counts[k, :] = np.bincount(labels[indices], minlength=N_CLASSES)

    print(f'SEED {args.seed} | alpha {args.alpha} | native 224x224 | 5 clients', flush=True)
    print(f'Client sizes: {counts} | partition seed: {partition_seed} | attempts: {attempts}')
    print('Rows=clients 1-5, columns=classes 0-8:')
    print(class_counts, flush=True)
    if args.partition_only:
        print('PARTITION PREVIEW COMPLETE — no training or output directories created.')
        return

    base = Path('results/high_resolution/native224_dirichlet_fedavg')
    checkpoints = Path('checkpoints/high_resolution/native224_dirichlet_fedavg')
    name = f'alpha{alpha_name(args.alpha)}_seed{args.seed}'
    output = base / name
    checkpoint_dir = checkpoints / name
    if output.exists() or checkpoint_dir.exists():
        raise SystemExit(f'STOP: Existing outputs: {output} / {checkpoint_dir}')
    output.mkdir(parents=True)
    checkpoint_dir.mkdir(parents=True)

    with (output / 'class_counts.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['client', 'total'] + [f'class_{c}' for c in range(N_CLASSES)])
        for k in range(N_CLIENTS):
            writer.writerow([k+1, counts[k]] + class_counts[k].tolist())

    (output / 'partition.json').write_text(json.dumps({
        'alpha': args.alpha, 'partition_seed': partition_seed,
        'partition_attempts': attempts, 'min_client_size': args.min_client_size,
        'train_indices': train_indices, 'val_indices': val_indices,
        'client_indices': clients, 'client_sizes': counts,
        'class_counts': class_counts.tolist(),
    }, indent=2))

    global_model = HQNN224NativePooled()
    check_device_and_model(global_model)
    criterion = nn.CrossEntropyLoss()
    val_loader = DataLoader(Subset(val_dataset, val_indices), batch_size=16, shuffle=False, num_workers=0)
    history = []
    best_f1 = float('-inf')
    patience_anchor = float('-inf')
    stale_rounds = 0
    started = time.perf_counter()
    stopped_early = False

    for round_number in range(1, args.max_rounds + 1):
        round_start = time.perf_counter()
        states = []
        training_seconds = 0.0
        for client_number, indices in enumerate(clients):
            local = HQNN224NativePooled()
            local.load_state_dict(global_model.state_dict())
            generator = torch.Generator().manual_seed(
                args.seed + 1000 * round_number + client_number
            )
            loader = DataLoader(
                Subset(train_dataset, indices), batch_size=args.batch_size,
                shuffle=True, num_workers=0, generator=generator
            )
            optimizer = torch.optim.Adam(local.parameters(), lr=0.003)
            local.train()
            t0 = time.perf_counter()
            for _ in range(args.local_epochs):
                for images, targets in loader:
                    targets = targets.reshape(-1).long()
                    optimizer.zero_grad()
                    logits = local(images)
                    loss = criterion(logits, targets)
                    if not torch.isfinite(loss):
                        raise RuntimeError('Non-finite client loss')
                    loss.backward()
                    qgrad = local.quantum.weights.grad
                    if qgrad is None or not torch.isfinite(qgrad).all():
                        raise RuntimeError('Missing/invalid quantum gradients')
                    optimizer.step()
            training_seconds += time.perf_counter() - t0
            states.append(snapshot(local))

        global_model.load_state_dict(weighted_fedavg(states, counts))
        metrics = evaluate(global_model, val_loader, criterion)
        score = metrics['val_macro_f1']
        if score > best_f1:
            best_f1 = score
            torch.save({
                'round': round_number, 'model_state': snapshot(global_model),
                'seed': args.seed, 'alpha': args.alpha, 'client_indices': clients,
                'val_indices': val_indices, 'val_macro_f1': best_f1,
                'val_accuracy': metrics['val_accuracy'],
                'val_loss': metrics['val_loss'],
                'architecture': 'HQNN224NativePooled',
                'checkpoint_selection': 'best_validation_macro_f1',
            }, checkpoint_dir / 'best_val_macro_f1.pt')

        if score > patience_anchor + args.min_delta:
            patience_anchor = score
            stale_rounds = 0
        else:
            stale_rounds += 1

        row = {
            'round': round_number, 'seed': args.seed, 'alpha': args.alpha,
            **metrics, 'best_val_macro_f1': best_f1,
            'stale_rounds': stale_rounds,
            'client_train_seconds': training_seconds,
            'round_seconds': time.perf_counter() - round_start,
        }
        history.append(row)
        with (output / 'history.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

        print(
            f'alpha={args.alpha:g} seed={args.seed} '
            f'ROUND {round_number}/{args.max_rounds} '
            f'Acc={metrics["val_accuracy"]:.2%} F1={score:.4f} '
            f'best={best_f1:.4f} patience={stale_rounds}/{args.patience} '
            f'time={row["round_seconds"]:.1f}s',
            flush=True,
        )
        if round_number >= args.min_rounds and stale_rounds >= args.patience:
            stopped_early = True
            print('EARLY STOPPING TRIGGERED', flush=True)
            break

    summary = {
        'architecture': 'HQNN224NativePooled', 'seed': args.seed, 'alpha': args.alpha,
        'client_count': N_CLIENTS, 'client_sizes': counts,
        'training_images': TRAIN_SIZE, 'validation_images': VAL_SIZE,
        'image_size': [224, 224], 'max_rounds': args.max_rounds,
        'completed_rounds': len(history), 'stopped_early': stopped_early,
        'patience': args.patience, 'min_rounds': args.min_rounds,
        'min_delta': args.min_delta, 'local_epochs': args.local_epochs,
        'best_val_macro_f1': best_f1,
        'best_round': int(max(history, key=lambda r: r['val_macro_f1'])['round']),
        'wall_seconds': time.perf_counter()-started,
        'checkpoint_selection': 'best_validation_macro_f1',
        'partition_rejection_attempts': attempts,
        'notes': 'Standard unbalanced label-wise Dirichlet; size-weighted FedAvg; fixed partition per alpha across model seeds; validation-based round stopping.',
    }
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print('EXPERIMENT COMPLETED\n' + json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
