#!/usr/bin/env python3
"""Experiment 9: teacher-student behavioral fidelity via frozen-QNN ridge calibration.

Requires model_qnn.py, compare_classical_qnn_multiseed.py and Experiment 6
source-final checkpoints. Uses training subset for calibration and validation
subset for evaluation. Does not evaluate test data.
"""
import argparse
import copy
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from compare_classical_qnn_multiseed import ClassicalCNN, datasets, seed_all
from model_qnn import HybridQNN


def write_csv(path, rows):
    if not rows:
        return
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def representation_mean(teacher, subset, batch_size):
    total = torch.zeros(4, dtype=torch.float64)
    count = 0
    for x, _ in DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0):
        z = torch.tanh(teacher.pre_quantum(teacher.features(x).flatten(1))) * math.pi
        total += z.double().sum(0).cpu()
        count += x.shape[0]
    return (total / count).float()


@torch.no_grad()
def collect(teacher, student, subset, batch_size):
    """Cache teacher logits and 4 quantum expectation values once per example."""
    teacher.eval()
    student.eval()
    qs, ts, ys = [], [], []
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)
    for x, y in loader:
        t = teacher(x)
        z = torch.tanh(student.pre_quantum(student.features(x).flatten(1))) * math.pi
        q = student.quantum(z)
        if q.ndim != 2 or q.shape[1] != 4:
            raise RuntimeError(f'Expected quantum features [batch,4], got {tuple(q.shape)}')
        qs.append(q.cpu().double())
        ts.append(t.cpu().double())
        ys.append(y.reshape(-1).cpu().long())
    return torch.cat(qs), torch.cat(ts), torch.cat(ys)


def ridge_fit(q, t, ridge):
    """Fit teacher logits using [quantum outputs, intercept], regularizing weights only."""
    x = torch.cat((q, torch.ones(q.shape[0], 1, dtype=q.dtype)), dim=1)
    penalty = torch.diag(torch.tensor([ridge] * q.shape[1] + [0.0], dtype=q.dtype))
    coef = torch.linalg.solve(x.T @ x + penalty, x.T @ t)
    return coef


def predict(q, coef):
    x = torch.cat((q, torch.ones(q.shape[0], 1, dtype=q.dtype)), dim=1)
    return x @ coef


def metrics(teacher_logits, student_logits, labels):
    pt = F.softmax(teacher_logits, dim=1)
    ps = F.softmax(student_logits, dim=1)
    m = 0.5 * (pt + ps)
    eps = 1e-12
    js = 0.5 * (
        (pt * ((pt + eps).log() - (m + eps).log())).sum(1)
        + (ps * ((ps + eps).log() - (m + eps).log())).sum(1)
    ).mean().item()
    return dict(
        teacher_accuracy=(teacher_logits.argmax(1) == labels).double().mean().item(),
        student_accuracy=(student_logits.argmax(1) == labels).double().mean().item(),
        prediction_agreement=(student_logits.argmax(1) == teacher_logits.argmax(1)).double().mean().item(),
        js_divergence=js,
        logit_mse=F.mse_loss(student_logits, teacher_logits).item(),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44, 45, 46])
    ap.add_argument('--data-seed', type=int, default=42)
    ap.add_argument('--train-size', type=int, default=5000)
    ap.add_argument('--calibration-size', type=int, default=1000)
    ap.add_argument('--val-size', type=int, default=200)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--ridge', type=float, default=1.0)
    ap.add_argument('--source-prefix', default='experiment6_5k')
    ap.add_argument('--prefix', default='experiment9_fidelity')
    args = ap.parse_args()
    if not (0 < args.calibration_size <= args.train_size):
        ap.error('Require 0 < calibration-size <= train-size')
    if args.val_size < 1 or args.batch_size < 1 or args.ridge <= 0:
        ap.error('Require positive val-size, batch-size and ridge')
    if len(set(args.seeds)) != len(args.seeds):
        ap.error('Seeds must be unique')
    torch.set_num_threads(1)
    train_subset, val_loader, _, _ = datasets(
        args.data_seed, args.train_size, args.val_size, args.batch_size)
    # datasets() supplies the validation loader; use its dataset to avoid
    # dependence on the validation loader's batch-size/shuffle settings.
    val_subset = val_loader.dataset
    # Same fixed calibration examples for all methods and seeds.
    calibration_subset = Subset(train_subset, list(range(args.calibration_size)))
    rows = []
    for seed in args.seeds:
        start = time.perf_counter()
        path = Path(f'{args.source_prefix}_seed{seed}_source_final.pt')
        if not path.exists():
            raise FileNotFoundError(f'Missing checkpoint: {path}')
        seed_all(seed)
        teacher = ClassicalCNN()
        teacher.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        mu = representation_mean(teacher, train_subset, args.batch_size)
        W = teacher.hidden.weight.detach().cpu()
        b = teacher.hidden.bias.detach().cpu()
        if W.shape != (24, 4) or b.shape != (24,):
            raise ValueError(f'Unexpected classical hidden dimensions: {W.shape}, {b.shape}')
        angles = math.pi * torch.tanh(W @ mu + b)
        seed_all(seed + 10000)
        base = HybridQNN()
        base.features.load_state_dict(teacher.features.state_dict())
        base.pre_quantum.load_state_dict(teacher.pre_quantum.state_dict())
        base.eval()
        print(f'\n========== SEED {seed} ==========', flush=True)
        for method, mapped in [('random', False), ('weight_mapped', True)]:
            student = copy.deepcopy(base)
            if mapped:
                with torch.no_grad():
                    student.quantum.weights.copy_(angles.reshape_as(student.quantum.weights))
            student.eval()
            q_cal, t_cal, _ = collect(teacher, student, calibration_subset, args.batch_size)
            q_val, t_val, y_val = collect(teacher, student, val_subset, args.batch_size)
            # Initial student classifier, before any calibration.
            initial_logits = F.linear(
                q_val, student.classifier.weight.detach().double(),
                student.classifier.bias.detach().double())
            initial = metrics(t_val, initial_logits, y_val)
            # Quantum parameters and classical backbone stay fixed.
            coef = ridge_fit(q_cal, t_cal, args.ridge)
            calibrated_logits = predict(q_val, coef)
            calibrated = metrics(t_val, calibrated_logits, y_val)
            for stage, result in [('initial', initial), ('calibrated', calibrated)]:
                rows.append(dict(seed=seed, method=method, stage=stage,
                                 calibration_size=args.calibration_size,
                                 ridge=args.ridge, **result))
                print(f'  {method:13s} {stage:10s}: '
                      f'acc={result["student_accuracy"]:.2%}, '
                      f'agree={result["prediction_agreement"]:.2%}, '
                      f'JS={result["js_divergence"]:.5f}, '
                      f'logit_MSE={result["logit_mse"]:.5f}', flush=True)
        write_csv(f'{args.prefix}_summary.csv', rows)
        print(f'  elapsed={time.perf_counter()-start:.1f}s; CSV saved', flush=True)
    print('\nAGGREGATE (mean across seeds; calibrated models)', flush=True)
    for method in ['random', 'weight_mapped']:
        group = [r for r in rows if r['method'] == method and r['stage'] == 'calibrated']
        for field in ['student_accuracy', 'prediction_agreement', 'js_divergence', 'logit_mse']:
            values = np.array([r[field] for r in group])
            sd = values.std(ddof=1) if len(values) > 1 else float('nan')
            print(f'  {method:13s} {field:21s}: {values.mean():.5f} ± {sd:.5f}')
    print('Calibration uses training images only; validation is evaluation only. No test set used.', flush=True)


if __name__ == '__main__':
    main()

