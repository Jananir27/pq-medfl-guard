#!/usr/bin/env python3
"""Experiment 8: classical-teacher to hybrid-QNN knowledge distillation.

Requires model_qnn.py, compare_classical_qnn_multiseed.py and Experiment 6
source-final checkpoints. Uses TRAIN labels/teacher outputs for optimization,
VALIDATION only for evaluation/selection. No test data is evaluated.

Controls: random supervised, weight-mapped supervised, random distillation,
weight-mapped distillation. Shared student backbone/classifier initialization
per seed; only quantum weights differ at initialization. Teacher/backbone frozen.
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
from torch.utils.data import DataLoader
from compare_classical_qnn_multiseed import ClassicalCNN, datasets, seed_all
from model_qnn import HybridQNN


def loader_for(subset, batch_size, seed, epoch):
    gen = torch.Generator().manual_seed(seed * 10000 + epoch)
    return DataLoader(subset, batch_size=batch_size, shuffle=True,
                      generator=gen, num_workers=0)


@torch.no_grad()
def representation_mean(source, subset, batch_size):
    source.eval()
    total, n = torch.zeros(4), 0
    for x, _ in DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0):
        z = torch.tanh(source.pre_quantum(source.features(x).flatten(1))) * math.pi
        total += z.sum(0).cpu()
        n += x.shape[0]
    return total / n


@torch.no_grad()
def evaluate_pair(teacher, student, loader):
    teacher.eval(); student.eval()
    n = correct_t = correct_s = agree = 0
    sum_kl = sum_js = sum_mae = sum_ce = 0.
    for x, y in loader:
        y = y.reshape(-1).long()
        t, s = teacher(x), student(x)
        if t.shape != s.shape or s.shape[0] != y.numel():
            raise ValueError(f'Shape mismatch: teacher={t.shape}, student={s.shape}, labels={y.shape}')
        pt, ps = t.softmax(1), s.softmax(1)
        mid = (pt + ps) / 2
        eps = 1e-12
        kl = (pt * ((pt + eps).log() - (ps + eps).log())).sum(1)
        js = 0.5 * ((pt * ((pt + eps).log() - (mid + eps).log())).sum(1)
                    + (ps * ((ps + eps).log() - (mid + eps).log())).sum(1))
        n += len(y)
        correct_t += (t.argmax(1) == y).sum().item()
        correct_s += (s.argmax(1) == y).sum().item()
        agree += (t.argmax(1) == s.argmax(1)).sum().item()
        sum_kl += kl.sum().item()
        sum_js += js.sum().item()
        sum_mae += (pt - ps).abs().mean(1).sum().item()
        sum_ce += F.cross_entropy(s, y, reduction='sum').item()
    return dict(teacher_accuracy=correct_t/n, student_accuracy=correct_s/n,
                prediction_agreement=agree/n, kl_teacher_student=sum_kl/n,
                js_divergence=sum_js/n, probability_mae=sum_mae/n,
                student_ce=sum_ce/n)


def train_epoch(student, teacher, subset, batch_size, seed, epoch, optimizer,
                distill, alpha, temperature):
    student.train(); teacher.eval()
    total, count = 0., 0
    for x, y in loader_for(subset, batch_size, seed, epoch):
        y = y.reshape(-1).long()
        optimizer.zero_grad(set_to_none=True)
        s = student(x)
        ce = F.cross_entropy(s, y)
        if distill:
            with torch.no_grad():
                t = teacher(x)
            kd = F.kl_div(F.log_softmax(s/temperature, dim=1),
                          F.softmax(t/temperature, dim=1), reduction='batchmean') * temperature**2
            loss = (1-alpha)*ce + alpha*kd
        else:
            loss = ce
        loss.backward()
        optimizer.step()
        total += loss.item()*len(y)
        count += len(y)
    return total/count


def save_csv(path, rows):
    if not rows:
        return
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[42,43,44,45,46])
    ap.add_argument('--data-seed', type=int, default=42)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--train-size', type=int, default=5000)
    ap.add_argument('--val-size', type=int, default=200)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--alpha', type=float, default=0.7,
                    help='Distillation-loss weight; 0=CE only, 1=teacher only')
    ap.add_argument('--temperature', type=float, default=2.0)
    ap.add_argument('--source-prefix', default='experiment6_5k')
    ap.add_argument('--prefix', default='experiment8_distillation')
    ap.add_argument('--freeze-backbone', action='store_true', default=True)
    args = ap.parse_args()
    if not (0 <= args.alpha <= 1) or args.temperature <= 0 or args.lr <= 0:
        ap.error('Require alpha in [0,1], temperature>0, lr>0')
    if min(args.epochs,args.train_size,args.val_size,args.batch_size) < 1:
        ap.error('Epochs and sizes must be positive')
    if len(set(args.seeds)) != len(args.seeds):
        ap.error('Seeds must be unique')
    torch.set_num_threads(1)
    train_subset, val_loader, _, _ = datasets(args.data_seed, args.train_size,
                                               args.val_size, args.batch_size)
    histories, summaries = [], []
    for seed in args.seeds:
        path = Path(f'{args.source_prefix}_seed{seed}_source_final.pt')
        if not path.exists():
            raise FileNotFoundError(f'Missing source checkpoint: {path}')
        seed_all(seed)
        teacher = ClassicalCNN()
        teacher.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        teacher.eval()
        for p in teacher.parameters(): p.requires_grad_(False)
        mu = representation_mean(teacher, train_subset, args.batch_size)
        W = teacher.hidden.weight.detach().cpu()
        b = teacher.hidden.bias.detach().cpu()
        if W.shape != (24,4) or b.shape != (24,):
            raise ValueError(f'Unexpected teacher hidden dimensions: {W.shape}, {b.shape}')
        angles = math.pi * torch.tanh(W @ mu + b)
        seed_all(seed+10000)
        base = HybridQNN()
        base.features.load_state_dict(teacher.features.state_dict())
        base.pre_quantum.load_state_dict(teacher.pre_quantum.state_dict())
        # Freeze transferred classical representation for a cleaner comparison.
        for p in base.features.parameters(): p.requires_grad_(False)
        for p in base.pre_quantum.parameters(): p.requires_grad_(False)
        methods = {
            'random_supervised': (False, False),
            'weight_supervised': (True, False),
            'random_distilled': (False, True),
            'weight_distilled': (True, True),
        }
        print(f'\n========== SEED {seed} ==========', flush=True)
        for method, (mapped, distill) in methods.items():
            model = copy.deepcopy(base)
            if mapped:
                with torch.no_grad():
                    model.quantum.weights.copy_(angles.reshape_as(model.quantum.weights))
            initial = evaluate_pair(teacher, model, val_loader)
            print(f'  {method}: initial acc={initial["student_accuracy"]:.2%}, '
                  f'agree={initial["prediction_agreement"]:.2%}, '
                  f'JS={initial["js_divergence"]:.5f}', flush=True)
            optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
            best_epoch, best_accuracy, best_ce = 0, -1., float('inf')
            best_metrics = None
            elapsed = 0.
            for epoch in range(1, args.epochs+1):
                t0 = time.perf_counter()
                train_loss = train_epoch(model, teacher, train_subset, args.batch_size,
                                         seed, epoch, optimizer, distill,
                                         args.alpha, args.temperature)
                elapsed += time.perf_counter()-t0
                metrics = evaluate_pair(teacher, model, val_loader)
                histories.append(dict(seed=seed, method=method, epoch=epoch,
                                      train_loss=train_loss, **metrics,
                                      cumulative_train_seconds=elapsed))
                if (metrics['student_accuracy'] > best_accuracy or
                    (metrics['student_accuracy'] == best_accuracy and
                     metrics['student_ce'] < best_ce)):
                    best_epoch = epoch
                    best_accuracy = metrics['student_accuracy']
                    best_ce = metrics['student_ce']
                    best_metrics = metrics.copy()
                if epoch in (1,10,20,30,args.epochs):
                    print(f'    epoch {epoch}: val={metrics["student_accuracy"]:.2%} '
                          f'agree={metrics["prediction_agreement"]:.2%} '
                          f'JS={metrics["js_divergence"]:.5f}', flush=True)
            summaries.append(dict(seed=seed, method=method,
                                  initial_accuracy=initial['student_accuracy'],
                                  initial_agreement=initial['prediction_agreement'],
                                  initial_js=initial['js_divergence'],
                                  best_epoch=best_epoch,
                                  best_val_accuracy=best_accuracy,
                                  best_val_agreement=best_metrics['prediction_agreement'],
                                  best_val_js=best_metrics['js_divergence'],
                                  best_val_kl=best_metrics['kl_teacher_student'],
                                  train_seconds=elapsed))
            print(f'  BEST {method}: epoch={best_epoch}, '
                  f'acc={best_accuracy:.2%}, '
                  f'agree={best_metrics["prediction_agreement"]:.2%}', flush=True)
        save_csv(f'{args.prefix}_summary.csv', summaries)
        save_csv(f'{args.prefix}_history.csv', histories)
        print('  Intermediate CSV files saved.', flush=True)
    print('\nAGGREGATE (mean ± sample SD of best-accuracy checkpoints)', flush=True)
    for method in ('random_supervised','weight_supervised','random_distilled','weight_distilled'):
        vals = np.array([r['best_val_accuracy'] for r in summaries if r['method']==method])
        agr = np.array([r['best_val_agreement'] for r in summaries if r['method']==method])
        print(f'  {method:20s} accuracy={vals.mean():.2%} ± {vals.std(ddof=1):.2%}; '
              f'agreement={agr.mean():.2%}', flush=True)
    print('Validation-only. Distillation is optimization, not direct function-preserving conversion.', flush=True)


if __name__ == '__main__':
    main()

