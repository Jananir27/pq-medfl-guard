#!/usr/bin/env python3
"""Matched teacher-guidance ablation for the PathMNIST hybrid QNN.

Four conditions: labels_only vs teacher_guided, each random vs weight_mapped.
Both conditions train the exact same quantum + 4->24 adapter + 24->9 head,
using the same batches, epochs, optimizer, initialization, and labels.
Teacher-guided adds a representation MSE term; labels-only does not.
Both conditions subsequently use the same separate ridge calibration protocol.
This is a test of *incremental* teacher representation guidance, not an
exact conversion test, and not a comparison with Experiment 10's pure
representation-only training objective.
"""
import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset

from compare_classical_qnn_multiseed import ClassicalCNN, datasets, seed_all
from model_qnn import HybridQNN
from experiment10_layerwise_conversion import (
    cache_teacher, quantum_features, ridge_fit, ridge_predict, score, write_csv
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', type=int, nargs='+', default=[42])
    p.add_argument('--data-seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--train-size', type=int, default=1500)
    p.add_argument('--calibration-size', type=int, default=300)
    p.add_argument('--val-size', type=int, default=200)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr', type=float, default=0.005)
    p.add_argument('--ridge', type=float, default=1.0)
    p.add_argument('--repr-weight', type=float, default=1.0)
    p.add_argument('--source-prefix', default='experiment6_5k')
    p.add_argument('--prefix', default='experiment12_pilot')
    a = p.parse_args()
    if not (0 < a.calibration_size < a.train_size):
        p.error('Require 0 < calibration-size < train-size')
    if min(a.epochs, a.val_size, a.batch_size) < 1 or a.lr <= 0 or a.ridge <= 0 or a.repr_weight < 0:
        p.error('Invalid hyperparameters')
    if len(set(a.seeds)) != len(a.seeds):
        p.error('Seeds must be unique')
    torch.set_num_threads(1)
    train_subset, val_loader, _, _ = datasets(a.data_seed, a.train_size, a.val_size, a.batch_size)
    n_repr = a.train_size - a.calibration_size
    train_part = Subset(train_subset, list(range(n_repr)))
    cal_part = Subset(train_subset, list(range(n_repr, a.train_size)))
    rows, history = [], []
    for seed in a.seeds:
        start = time.perf_counter()
        path = Path(f'{a.source_prefix}_seed{seed}_source_final.pt')
        if not path.exists():
            raise FileNotFoundError(f'Missing pretrained teacher checkpoint: {path}')
        seed_all(seed)
        teacher = ClassicalCNN()
        teacher.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        teacher.eval()
        for par in teacher.parameters():
            par.requires_grad_(False)
        z_train, h_train, _, y_train = cache_teacher(teacher, train_part, a.batch_size)
        z_cal, _, t_cal, _ = cache_teacher(teacher, cal_part, a.batch_size)
        z_val, h_val, t_val, y_val = cache_teacher(teacher, val_loader.dataset, a.batch_size)
        mu = torch.cat([z_train, z_cal]).mean(0)
        w, b = teacher.hidden.weight.detach(), teacher.hidden.bias.detach()
        if w.shape != (24, 4) or b.shape != (24,):
            raise ValueError(f'Expected teacher hidden (24,4), got {tuple(w.shape)}')
        mapped_angles = math.pi * torch.tanh(w @ mu + b)
        seed_all(seed + 10000)
        base = HybridQNN()
        base.features.load_state_dict(teacher.features.state_dict())
        base.pre_quantum.load_state_dict(teacher.pre_quantum.state_dict())
        base_adapter = nn.Linear(4, 24)
        base_head = nn.Linear(24, 9)
        print(f'\n========== SEED {seed} ==========', flush=True)
        for init in ['random', 'weight_mapped']:
            for objective in ['labels_only', 'teacher_guided']:
                method = f'{objective}_{init}'
                model = copy.deepcopy(base)
                adapter = copy.deepcopy(base_adapter)
                head = copy.deepcopy(base_head)
                if init == 'weight_mapped':
                    with torch.no_grad():
                        model.quantum.weights.copy_(mapped_angles.reshape_as(model.quantum.weights))
                # Same number of trainable parameters for both objectives.
                optimizer = torch.optim.Adam(
                    list(model.quantum.parameters()) + list(adapter.parameters()) + list(head.parameters()),
                    lr=a.lr
                )
                ds = TensorDataset(z_train, h_train, y_train)
                for epoch in range(1, a.epochs + 1):
                    model.quantum.train(); adapter.train(); head.train()
                    g = torch.Generator().manual_seed(seed * 10000 + epoch)
                    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=True, generator=g, num_workers=0)
                    total_ce = total_repr = 0.0
                    for z, h, y in loader:
                        optimizer.zero_grad(set_to_none=True)
                        q = model.quantum(z)
                        rep = adapter(q)
                        logits = head(rep)
                        ce = F.cross_entropy(logits, y)
                        repr_loss = F.mse_loss(rep, h)
                        loss = ce + (a.repr_weight * repr_loss if objective == 'teacher_guided' else 0.0)
                        loss.backward()
                        optimizer.step()
                        total_ce += ce.item() * len(z)
                        total_repr += repr_loss.item() * len(z)
                    history.append(dict(seed=seed, method=method, epoch=epoch,
                                        train_ce=total_ce / len(ds),
                                        train_repr_mse=total_repr / len(ds)))
                    if epoch in (1, a.epochs) or epoch % 5 == 0:
                        print(f'  {method:29s} epoch {epoch:2d}: '
                              f'CE={total_ce/len(ds):.5f}, repr_MSE={total_repr/len(ds):.5f}', flush=True)
                q_cal = quantum_features(model, z_cal, a.batch_size)
                q_val = quantum_features(model, z_val, a.batch_size)
                # Same downstream classifier calibration for all conditions.
                coef = ridge_fit(q_cal, t_cal, a.ridge)
                s_val = ridge_predict(q_val, coef)
                metrics = score(t_val, s_val, y_val)
                with torch.no_grad():
                    repr_mse = F.mse_loss(adapter(q_val), h_val).item()
                rows.append(dict(seed=seed, method=method, objective=objective,
                                 initialization=init, representation_val_mse=repr_mse,
                                 **metrics))
                print(f'  {method:29s} VALIDATION: repr_MSE={repr_mse:.5f}, '
                      f'acc={metrics["student_accuracy"]:.2%}, '
                      f'agree={metrics["prediction_agreement"]:.2%}, '
                      f'JS={metrics["js_divergence"]:.5f}, '
                      f'logit_MSE={metrics["logit_mse"]:.5f}', flush=True)
        write_csv(f'{a.prefix}_summary.csv', rows)
        write_csv(f'{a.prefix}_history.csv', history)
        print(f'  elapsed={time.perf_counter()-start:.1f}s; CSV saved', flush=True)
    print('\nAGGREGATE (mean ± sample SD across seeds)', flush=True)
    for init in ['random', 'weight_mapped']:
        for objective in ['labels_only', 'teacher_guided']:
            method = f'{objective}_{init}'
            subset = [r for r in rows if r['method'] == method]
            for key in ['representation_val_mse', 'student_accuracy', 'prediction_agreement',
                        'js_divergence', 'logit_mse']:
                values = np.array([r[key] for r in subset])
                sd = values.std(ddof=1) if len(values) > 1 else float('nan')
                print(f'  {method:29s} {key:24s}: {values.mean():.5f} ± {sd:.5f}')
    print('Matched trainable parameters, data, optimizer, and training steps; identical ridge calibration.')
    print('Teacher-guided means CE plus teacher hidden-representation MSE; labels-only means CE alone.')
    print('Frozen pretrained feature extractor is shared by both methods; this is NOT training from scratch.')
    print('Validation is evaluation only; no untouched test set is used here.')


if __name__ == '__main__':
    main()

