#!/usr/bin/env python3
"""Experiment 10: teacher-guided quantum representation conversion.

Requires model_qnn.py (lightning.qubit recommended),
compare_classical_qnn_multiseed.py, and Experiment 6 source-final checkpoints.

Train quantum weights + a 4->24 adapter to mimic the classical hidden activation.
Freeze the source CNN features/projection. Fit the final 4->9 logit classifier
with ridge regression on a separate training-only calibration split.
Compare random and weight-mapped quantum initializations under matched conditions.
Validation is for reporting only, not model selection. No test data is used.
"""
import argparse
import copy
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset

from compare_classical_qnn_multiseed import ClassicalCNN, datasets, seed_all
from model_qnn import HybridQNN


def write_csv(path, rows):
    if not rows:
        return
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@torch.no_grad()
def cache_teacher(teacher, subset, batch_size):
    """Cache shared 4D quantum inputs, 24D teacher hidden targets, logits, labels."""
    teacher.eval()
    zs, hs, ts, ys = [], [], [], []
    for x, y in DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0):
        z = torch.tanh(teacher.pre_quantum(teacher.features(x).flatten(1))) * math.pi
        # Assumes ClassicalCNN.forward uses tanh(hidden(z)), as in prior experiments.
        h = torch.tanh(teacher.hidden(z))
        t = teacher(x)
        zs.append(z.detach().cpu())
        hs.append(h.detach().cpu())
        ts.append(t.detach().cpu().double())
        ys.append(y.reshape(-1).cpu().long())
    return torch.cat(zs), torch.cat(hs), torch.cat(ts), torch.cat(ys)


def ridge_fit(q, targets, lam):
    q, targets = q.double(), targets.double()
    x = torch.cat([q, torch.ones(len(q), 1, dtype=q.dtype)], dim=1)
    reg = torch.diag(torch.tensor([lam] * q.shape[1] + [0.], dtype=q.dtype))
    coef = torch.linalg.solve(x.T @ x + reg, x.T @ targets)
    return coef


def ridge_predict(q, coef):
    x = torch.cat([q.double(), torch.ones(len(q), 1, dtype=torch.float64)], dim=1)
    return x @ coef


def score(t, s, y):
    pt, ps = t.softmax(1), s.softmax(1)
    m = (pt + ps) / 2
    eps = 1e-12
    js = 0.5 * ((pt * ((pt + eps).log() - (m + eps).log())).sum(1)
                + (ps * ((ps + eps).log() - (m + eps).log())).sum(1)).mean()
    return dict(teacher_accuracy=(t.argmax(1) == y).double().mean().item(),
                student_accuracy=(s.argmax(1) == y).double().mean().item(),
                prediction_agreement=(t.argmax(1) == s.argmax(1)).double().mean().item(),
                js_divergence=js.item(), logit_mse=F.mse_loss(s, t).item())


@torch.no_grad()
def quantum_features(model, z, batch_size):
    model.eval()
    return torch.cat([model.quantum(part).detach().cpu()
                      for part in z.split(batch_size)], dim=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', type=int, nargs='+', default=[42])
    p.add_argument('--data-seed', type=int, default=42)
    p.add_argument('--train-size', type=int, default=5000)
    p.add_argument('--calibration-size', type=int, default=1000)
    p.add_argument('--val-size', type=int, default=200)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--lr', type=float, default=0.005)
    p.add_argument('--ridge', type=float, default=1.0)
    p.add_argument('--source-prefix', default='experiment6_5k')
    p.add_argument('--prefix', default='experiment10_pilot')
    args = p.parse_args()
    if not (0 < args.calibration_size < args.train_size):
        p.error('Require 0 < calibration-size < train-size (disjoint training and calibration)')
    if min(args.epochs, args.batch_size, args.val_size) < 1 or args.lr <= 0 or args.ridge <= 0:
        p.error('Invalid epochs, batch size, validation size, learning rate, or ridge')
    if len(set(args.seeds)) != len(args.seeds):
        p.error('Seeds must be unique')
    torch.set_num_threads(1)
    train_subset, val_loader, _, _ = datasets(args.data_seed, args.train_size,
                                              args.val_size, args.batch_size)
    # Separate training-only subsets; no calibration/representation overlap.
    n_repr = args.train_size - args.calibration_size
    repr_subset = Subset(train_subset, list(range(n_repr)))
    cal_subset = Subset(train_subset, list(range(n_repr, args.train_size)))
    rows, history = [], []
    for seed in args.seeds:
        start = time.perf_counter()
        ckpt = Path(f'{args.source_prefix}_seed{seed}_source_final.pt')
        if not ckpt.exists():
            raise FileNotFoundError(f'Missing checkpoint: {ckpt}')
        seed_all(seed)
        teacher = ClassicalCNN()
        teacher.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
        teacher.eval()
        for param in teacher.parameters():
            param.requires_grad_(False)
        z_train, h_train, _, _ = cache_teacher(teacher, repr_subset, args.batch_size)
        z_cal, _, t_cal, _ = cache_teacher(teacher, cal_subset, args.batch_size)
        z_val, h_val, t_val, y_val = cache_teacher(teacher, val_loader.dataset, args.batch_size)
        mu = (torch.cat([z_train, z_cal], dim=0)).mean(0)
        W, b = teacher.hidden.weight.detach(), teacher.hidden.bias.detach()
        if W.shape != (24, 4) or b.shape != (24,):
            raise ValueError(f'Expected hidden weight (24,4), bias (24,), got {W.shape}, {b.shape}')
        angles = math.pi * torch.tanh(W @ mu + b)
        seed_all(seed + 10000)
        base = HybridQNN()
        base.features.load_state_dict(teacher.features.state_dict())
        base.pre_quantum.load_state_dict(teacher.pre_quantum.state_dict())
        # Same adapter initialization for both methods.
        adapter_base = nn.Linear(4, 24)
        print(f'\n========== SEED {seed} ==========', flush=True)
        for method, mapped in [('random', False), ('weight_mapped', True)]:
            model = copy.deepcopy(base)
            adapter = copy.deepcopy(adapter_base)
            if mapped:
                with torch.no_grad():
                    model.quantum.weights.copy_(angles.reshape_as(model.quantum.weights))
            # Only quantum weights and adapter are trained in this stage.
            opt = torch.optim.Adam(list(model.quantum.parameters()) +
                                   list(adapter.parameters()), lr=args.lr)
            ds = TensorDataset(z_train, h_train)
            for epoch in range(1, args.epochs + 1):
                model.quantum.train()
                adapter.train()
                generator = torch.Generator().manual_seed(seed * 10000 + epoch)
                loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                                    generator=generator, num_workers=0)
                total = 0.0
                for z, h in loader:
                    opt.zero_grad(set_to_none=True)
                    q = model.quantum(z)
                    loss = F.mse_loss(adapter(q), h)
                    loss.backward()
                    opt.step()
                    total += loss.item() * len(z)
                history.append(dict(seed=seed, method=method, epoch=epoch,
                                    representation_train_mse=total / len(ds)))
                if epoch in (1, args.epochs) or epoch % 5 == 0:
                    print(f'  {method:13s} epoch {epoch:2d}: '
                          f'representation MSE={total / len(ds):.6f}', flush=True)
            # Frozen quantum circuit; fit classifier on disjoint calibration images.
            q_cal = quantum_features(model, z_cal, args.batch_size)
            q_val = quantum_features(model, z_val, args.batch_size)
            coef = ridge_fit(q_cal, t_cal, args.ridge)
            logits = ridge_predict(q_val, coef)
            m = score(t_val, logits, y_val)
            with torch.no_grad():
                repr_mse = F.mse_loss(adapter(q_val), h_val).item()
            rows.append(dict(seed=seed, method=method, epochs=args.epochs,
                             representation_val_mse=repr_mse, **m))
            print(f'  {method:13s} VALIDATION: '
                  f'repr_MSE={repr_mse:.5f}, acc={m["student_accuracy"]:.2%}, '
                  f'agree={m["prediction_agreement"]:.2%}, '
                  f'JS={m["js_divergence"]:.5f}, logit_MSE={m["logit_mse"]:.5f}',
                  flush=True)
        write_csv(f'{args.prefix}_summary.csv', rows)
        write_csv(f'{args.prefix}_history.csv', history)
        print(f'  elapsed={time.perf_counter()-start:.1f}s; CSV saved', flush=True)
    print('\nAGGREGATE (mean across seeds)', flush=True)
    for method in ['random', 'weight_mapped']:
        group = [r for r in rows if r['method'] == method]
        for field in ['representation_val_mse', 'student_accuracy',
                      'prediction_agreement', 'js_divergence', 'logit_mse']:
            vals = np.array([r[field] for r in group])
            sd = vals.std(ddof=1) if len(vals) > 1 else float('nan')
            print(f'  {method:13s} {field:24s}: {vals.mean():.5f} ± {sd:.5f}')
    print('Training/calibration are disjoint training-only subsets. Validation is evaluation only.')
    print('This is learned approximate conversion, not exact function-preserving weight conversion.')


if __name__ == '__main__':
    main()

