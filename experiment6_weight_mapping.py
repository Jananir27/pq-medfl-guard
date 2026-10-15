#!/usr/bin/env python3
"""Experiment 6: validation-only classical-to-quantum initialization ablation.
Requires model_qnn.py and compare_classical_qnn_multiseed.py in the same directory.
"""
import argparse
import copy
import csv
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from compare_classical_qnn_multiseed import ClassicalCNN, datasets, evaluate, seed_all, train_epoch
from model_qnn import HybridQNN


def loader_for(subset, batch_size, seed, epoch, shuffle=True):
    gen = torch.Generator().manual_seed(seed * 10000 + epoch)
    return DataLoader(subset, batch_size=batch_size, shuffle=shuffle,
                      generator=gen, num_workers=0)


@torch.no_grad()
def representation_mean(source, train_subset, batch_size):
    """Mean of the exact four-dimensional inputs to source.hidden over training images."""
    source.eval()
    total = torch.zeros(4)
    count = 0
    for images, _ in DataLoader(train_subset, batch_size=batch_size, shuffle=False, num_workers=0):
        features = source.features(images).flatten(1)
        z = torch.tanh(source.pre_quantum(features)) * torch.pi
        total += z.sum(0).cpu()
        count += z.shape[0]
    return total / count


def checkpoint(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44, 45, 46])
    ap.add_argument('--data-seed', type=int, default=42)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--train-size', type=int, default=5000)
    ap.add_argument('--val-size', type=int, default=200)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--prefix', default='experiment6_5k')
    args = ap.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 for s in args.seeds):
        ap.error('Seeds must be distinct nonnegative integers')
    if min(args.epochs, args.train_size, args.val_size, args.batch_size) < 1 or args.lr <= 0:
        ap.error('Epochs/sizes/batch size and learning rate must be positive')
    torch.set_num_threads(1)
    train_subset, val_loader, _, _ = datasets(args.data_seed, args.train_size,
                                               args.val_size, args.batch_size)
    summary_rows, history_rows, init_rows = [], [], []
    for seed in args.seeds:
        print(f'\n========== SEED {seed} ==========', flush=True)
        seed_all(seed)
        source = ClassicalCNN()
        source_opt = torch.optim.Adam(source.parameters(), lr=args.lr)
        source_best_acc, source_best_loss = -1., float('inf')
        source_best_state = None
        source_seconds = 0.0
        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            train_epoch(source, loader_for(train_subset, args.batch_size, seed, epoch), source_opt)
            source_seconds += time.perf_counter() - t0
            val_loss, val_acc = evaluate(source, val_loader)
            if val_acc > source_best_acc or (val_acc == source_best_acc and val_loss < source_best_loss):
                source_best_acc, source_best_loss = val_acc, val_loss
                source_best_state = checkpoint(source)
            if epoch in (1, 10, 20, 30, args.epochs):
                print(f'  source epoch {epoch}: val={val_acc:.2%}; best={source_best_acc:.2%}', flush=True)
        # Use FINAL source checkpoint for initialization, matching Experiment 5.
        torch.save(source_best_state, f'{args.prefix}_seed{seed}_source_best.pt')
        torch.save(checkpoint(source), f'{args.prefix}_seed{seed}_source_final.pt')
        mu = representation_mean(source, train_subset, args.batch_size)
        bias = source.hidden.bias.detach().cpu()
        weight = source.hidden.weight.detach().cpu()
        if weight.shape != (24, 4) or bias.shape != (24,):
            raise ValueError(f'Unexpected source hidden shapes: {weight.shape}, {bias.shape}')
        bias_angles = math.pi * torch.tanh(bias)
        weight_angles = math.pi * torch.tanh(weight @ mu + bias)
        if not torch.isfinite(weight_angles).all():
            raise ValueError('Nonfinite weight-informed angles')
        # Local generator avoids modifying global RNG; permutation fixed within seed.
        perm = torch.randperm(24, generator=torch.Generator().manual_seed(seed + 30000))
        shuffled_angles = weight_angles[perm]
        seed_all(seed + 10000)
        base = HybridQNN()
        base.features.load_state_dict(source.features.state_dict())
        base.pre_quantum.load_state_dict(source.pre_quantum.state_dict())
        methods = {
            'random': None,
            'bias_mapped': bias_angles,
            'weight_mapped': weight_angles,
            'weight_shuffled': shuffled_angles,
        }
        for name, angles in methods.items():
            model = copy.deepcopy(base)
            if angles is not None:
                if angles.numel() != model.quantum.weights.numel():
                    raise ValueError(f'{name}: angle shape mismatch')
                with torch.no_grad():
                    model.quantum.weights.copy_(angles.reshape_as(model.quantum.weights))
            init_loss, init_acc = evaluate(model, val_loader)
            init_rows.append(dict(seed=seed, model=name, initial_val_accuracy=init_acc,
                                  initial_val_loss=init_loss,
                                  angle_norm=float(model.quantum.weights.detach().norm()),
                                  source_best_val_accuracy=source_best_acc))
            print(f'  {name}: initial val={init_acc:.2%}', flush=True)
            opt = torch.optim.Adam(model.parameters(), lr=args.lr)
            best_acc, best_loss, best_epoch = -1., float('inf'), 0
            best_state = None
            elapsed = 0.0
            for epoch in range(1, args.epochs + 1):
                t0 = time.perf_counter()
                tr_loss, tr_acc, grad = train_epoch(
                    model, loader_for(train_subset, args.batch_size, seed, epoch), opt)
                elapsed += time.perf_counter() - t0
                va_loss, va_acc = evaluate(model, val_loader)
                history_rows.append(dict(seed=seed, model=name, epoch=epoch,
                                         train_loss=tr_loss, train_accuracy=tr_acc,
                                         val_loss=va_loss, val_accuracy=va_acc,
                                         quantum_gradient_norm=grad,
                                         cumulative_train_seconds=elapsed))
                if va_acc > best_acc or (va_acc == best_acc and va_loss < best_loss):
                    best_acc, best_loss, best_epoch = va_acc, va_loss, epoch
                    best_state = checkpoint(model)
                if epoch in (1, 10, 20, 30, args.epochs):
                    print(f'    epoch {epoch}: val={va_acc:.2%}, best={best_acc:.2%}, grad={grad:.4g}', flush=True)
            path = f'{args.prefix}_seed{seed}_{name}_best.pt'
            torch.save(best_state, path)
            summary_rows.append(dict(seed=seed, model=name, best_epoch=best_epoch,
                                     best_val_accuracy=best_acc, best_val_loss=best_loss,
                                     initial_val_accuracy=init_acc,
                                     train_seconds=elapsed, source_train_seconds=source_seconds,
                                     checkpoint=path))
            print(f'  BEST {name}: epoch={best_epoch}, val={best_acc:.2%}, train={elapsed:.1f}s', flush=True)
        # Save after each seed so completed work survives interruption.
        for suffix, rows in [('summary', summary_rows), ('history', history_rows),
                             ('initialization', init_rows)]:
            path = Path(f'{args.prefix}_{suffix}.csv')
            with path.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            print('Saved:', path, flush=True)
    print('\nAggregate best validation accuracy (mean ± sample SD):', flush=True)
    for name in ('random', 'bias_mapped', 'weight_mapped', 'weight_shuffled'):
        values = np.array([r['best_val_accuracy'] for r in summary_rows if r['model'] == name])
        print(f'  {name}: {values.mean():.2%} ± {values.std(ddof=1) if len(values)>1 else 0:.2%}', flush=True)
    print('Validation-only pilot. No test evaluation. Mapping is heuristic, not function preserving.', flush=True)


if __name__ == '__main__':
    main()

