#!/usr/bin/env python3
"""Experiment 11: PCA-guided classical-to-quantum representation transfer.

Compare random, heuristic weight-mapped and shuffled-mapped circuit starts.
Fit PCA on representation-training samples only (no validation/calibration leakage).
Train quantum circuit to reproduce 4D PCA teacher hidden targets; fit a ridge
logit head on a disjoint calibration split. Evaluation is validation-only.

Requires compare_classical_qnn_multiseed.py, model_qnn.py, and source checkpoints.
"""
import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset

from compare_classical_qnn_multiseed import ClassicalCNN, datasets, seed_all
from model_qnn import HybridQNN


def write_csv(path, rows):
    if rows:
        with open(path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


@torch.no_grad()
def teacher_cache(teacher, dataset, batch_size):
    zs, hs, logits, labels = [], [], [], []
    teacher.eval()
    for x, y in DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0):
        z = torch.tanh(teacher.pre_quantum(teacher.features(x).flatten(1))) * math.pi
        h = torch.tanh(teacher.hidden(z))
        zs.append(z.cpu())
        hs.append(h.cpu())
        logits.append(teacher(x).cpu().double())
        labels.append(y.reshape(-1).cpu().long())
    return torch.cat(zs), torch.cat(hs), torch.cat(logits), torch.cat(labels)


def fit_pca(h):
    """Train-only PCA; map projected values into circuit's [-1,1] output range."""
    mean = h.mean(dim=0)
    centered = h - mean
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    components = vh[:4].T.contiguous()
    projection = centered @ components
    scale = projection.std(dim=0, unbiased=False).clamp_min(1e-6)
    return mean, components, scale


def pca_targets(h, pca):
    mean, components, scale = pca
    # Fixed train-derived transform, bounded like Pauli-Z expectation values.
    return torch.tanh(((h - mean) @ components) / scale)


def ridge_fit(q, targets, lam):
    q, targets = q.double(), targets.double()
    x = torch.cat((q, torch.ones(len(q), 1, dtype=q.dtype)), dim=1)
    reg = torch.diag(torch.tensor([lam] * q.shape[1] + [0.0], dtype=q.dtype))
    return torch.linalg.solve(x.T @ x + reg, x.T @ targets)


def ridge_predict(q, coef):
    x = torch.cat((q.double(), torch.ones(len(q), 1, dtype=torch.float64)), dim=1)
    return x @ coef


def metrics(teacher_logits, student_logits, labels):
    pt = teacher_logits.softmax(dim=1)
    ps = student_logits.softmax(dim=1)
    mid = 0.5 * (pt + ps)
    js = 0.5 * (F.kl_div(mid.clamp_min(1e-12).log(), pt, reduction='batchmean') +
                F.kl_div(mid.clamp_min(1e-12).log(), ps, reduction='batchmean'))
    return {
        'teacher_accuracy': (teacher_logits.argmax(1) == labels).double().mean().item(),
        'student_accuracy': (student_logits.argmax(1) == labels).double().mean().item(),
        'prediction_agreement': (teacher_logits.argmax(1) == student_logits.argmax(1)).double().mean().item(),
        'js_divergence': js.item(),
        'logit_mse': F.mse_loss(student_logits, teacher_logits).item(),
    }


@torch.no_grad()
def circuit_features(model, z, batch_size):
    model.quantum.eval()
    return torch.cat([model.quantum(batch).detach().cpu() for batch in z.split(batch_size)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42])
    parser.add_argument('--data-seed', type=int, default=42)
    parser.add_argument('--train-size', type=int, default=1500)
    parser.add_argument('--calibration-size', type=int, default=300)
    parser.add_argument('--val-size', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=0.005)
    parser.add_argument('--ridge', type=float, default=1.0)
    parser.add_argument('--source-prefix', default='experiment6_5k')
    parser.add_argument('--prefix', default='experiment11_pilot')
    args = parser.parse_args()
    if not (0 < args.calibration_size < args.train_size):
        parser.error('Require 0 < calibration-size < train-size')
    if args.train_size - args.calibration_size < 5:
        parser.error('Need at least 5 representation training samples for PCA')
    if args.epochs < 1 or args.batch_size < 1 or args.val_size < 1 or args.lr <= 0 or args.ridge <= 0:
        parser.error('Invalid positive numeric parameter')
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('Seeds must be unique')
    torch.set_num_threads(1)
    train, val_loader, _, _ = datasets(args.data_seed, args.train_size, args.val_size, args.batch_size)
    split = args.train_size - args.calibration_size
    repr_set = Subset(train, list(range(split)))
    cal_set = Subset(train, list(range(split, args.train_size)))
    rows, history = [], []
    for seed in args.seeds:
        started = time.perf_counter()
        ckpt = Path(f'{args.source_prefix}_seed{seed}_source_final.pt')
        if not ckpt.exists():
            raise FileNotFoundError(f'Missing teacher checkpoint: {ckpt}')
        seed_all(seed)
        teacher = ClassicalCNN()
        teacher.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
        teacher.eval()
        for param in teacher.parameters():
            param.requires_grad_(False)
        z_train, h_train, _, _ = teacher_cache(teacher, repr_set, args.batch_size)
        z_cal, _, t_cal, _ = teacher_cache(teacher, cal_set, args.batch_size)
        z_val, h_val, t_val, y_val = teacher_cache(teacher, val_loader.dataset, args.batch_size)
        pca = fit_pca(h_train)
        target_train, target_val = pca_targets(h_train, pca), pca_targets(h_val, pca)
        # Mapping uses training representation inputs only, not calibration/validation.
        mu = z_train.mean(dim=0)
        W, b = teacher.hidden.weight.detach(), teacher.hidden.bias.detach()
        if W.shape != (24, 4) or b.shape != (24,):
            raise ValueError(f'Expected hidden weight (24,4), bias (24,), got {W.shape}, {b.shape}')
        angles = math.pi * torch.tanh(W @ mu + b)
        seed_all(seed + 10000)
        initial = HybridQNN()
        if tuple(initial.quantum.weights.shape) != (2, 4, 3):
            raise ValueError('Expected 24 circuit parameters (2 layers, 4 qubits, 3 rotations)')
        print(f'\n========== SEED {seed} ==========', flush=True)
        for method in ('random', 'weight_mapped', 'shuffled_mapped'):
            # Reinitialize identically for each method, then replace quantum weights only.
            seed_all(seed + 10000)
            model = HybridQNN()
            if method != 'random':
                chosen = angles.clone()
                if method == 'shuffled_mapped':
                    perm = torch.randperm(24, generator=torch.Generator().manual_seed(seed + 70000))
                    chosen = chosen[perm]
                with torch.no_grad():
                    model.quantum.weights.copy_(chosen.reshape_as(model.quantum.weights))
            optimizer = torch.optim.Adam(model.quantum.parameters(), lr=args.lr)
            training = TensorDataset(z_train, target_train)
            for epoch in range(1, args.epochs + 1):
                model.quantum.train()
                loader = DataLoader(training, batch_size=args.batch_size, shuffle=True,
                                    generator=torch.Generator().manual_seed(seed * 10000 + epoch), num_workers=0)
                loss_sum = 0.0
                for z, target in loader:
                    optimizer.zero_grad(set_to_none=True)
                    q = model.quantum(z)
                    loss = F.mse_loss(q, target)
                    loss.backward()
                    optimizer.step()
                    loss_sum += loss.item() * len(z)
                train_mse = loss_sum / len(training)
                history.append({'seed': seed, 'method': method, 'epoch': epoch,
                                'pca_train_mse': train_mse})
                if epoch == 1 or epoch == args.epochs or epoch % 5 == 0:
                    print(f'  {method:15s} epoch {epoch:2d}: PCA MSE={train_mse:.6f}', flush=True)
            q_cal = circuit_features(model, z_cal, args.batch_size)
            q_val = circuit_features(model, z_val, args.batch_size)
            head = ridge_fit(q_cal, t_cal, args.ridge)
            student_logits = ridge_predict(q_val, head)
            m = metrics(t_val, student_logits, y_val)
            pca_mse = F.mse_loss(q_val, target_val).item()
            rows.append({'seed': seed, 'method': method, 'epochs': args.epochs,
                         'pca_val_mse': pca_mse, **m})
            print(f'  {method:15s} VALIDATION: PCA_MSE={pca_mse:.5f}, '
                  f'acc={m["student_accuracy"]:.2%}, agree={m["prediction_agreement"]:.2%}, '
                  f'JS={m["js_divergence"]:.5f}, logit_MSE={m["logit_mse"]:.5f}', flush=True)
        write_csv(f'{args.prefix}_summary.csv', rows)
        write_csv(f'{args.prefix}_history.csv', history)
        print(f'  elapsed={time.perf_counter()-started:.1f}s; CSV saved', flush=True)
    print('\nAGGREGATE (mean ± sample SD across seeds)', flush=True)
    for method in ('random', 'weight_mapped', 'shuffled_mapped'):
        subset = [r for r in rows if r['method'] == method]
        for metric in ('pca_val_mse', 'student_accuracy', 'prediction_agreement',
                       'js_divergence', 'logit_mse'):
            vals = np.asarray([r[metric] for r in subset], dtype=float)
            sd = vals.std(ddof=1) if len(vals) > 1 else float('nan')
            print(f'  {method:15s} {metric:24s}: {vals.mean():.5f} ± {sd:.5f}', flush=True)
    print('PCA fit on representation-training split only; calibration and validation disjoint.')
    print('This tests learned approximate conversion, not exact function preservation.')


if __name__ == '__main__':
    main()

