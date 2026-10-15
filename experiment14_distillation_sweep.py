#!/usr/bin/env python3
"""Experiment 14: matched distillation-weight sweep for hybrid QNN.

Run from the same directory as experiment12_teacher_guidance_ablation.py.
Frozen pretrained teacher CNN feature extractor and 4D projection are shared.
Quantum layer, 4->24 adapter and 24->9 head are trainable in every condition.
Evaluation uses the SAME disjoint ridge calibration as Experiment 12, fitted
on quantum outputs against teacher logits. The trained head is the primary evaluation.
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
    p.add_argument('--seeds', nargs='+', type=int, default=[42])
    p.add_argument('--data-seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--train-size', type=int, default=1500)
    p.add_argument('--calibration-size', type=int, default=300)
    p.add_argument('--val-size', type=int, default=200)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr', type=float, default=0.005)
    p.add_argument('--ridge', type=float, default=1.0)
    p.add_argument('--repr-weight', type=float, default=1.0)
    p.add_argument('--distill-weights', nargs='+', type=float, default=[0.0, 0.1, 0.3, 0.5, 1.0])
    p.add_argument('--temperature', type=float, default=2.0)
    p.add_argument('--source-prefix', default='experiment6_5k')
    p.add_argument('--prefix', default='experiment14_pilot')
    a = p.parse_args()
    if not 0 < a.calibration_size < a.train_size:
        p.error('Require 0 < calibration-size < train-size')
    if min(a.epochs, a.val_size, a.batch_size) < 1 or a.lr <= 0 or a.ridge <= 0:
        p.error('Invalid training parameters')
    if a.repr_weight < 0 or any(w < 0 for w in a.distill_weights) or a.temperature <= 0:
        p.error('Weights must be nonnegative and temperature must be positive')
    if len(set(a.seeds)) != len(a.seeds):
        p.error('Seeds must be unique')

    torch.set_num_threads(1)
    train_subset, val_loader, _, _ = datasets(a.data_seed, a.train_size, a.val_size, a.batch_size)
    split = a.train_size - a.calibration_size
    train_part = Subset(train_subset, list(range(split)))
    cal_part = Subset(train_subset, list(range(split, a.train_size)))
    rows, history = [], []
    objectives = [('labels_only', 0.0)] + [('prediction_guided', w) for w in a.distill_weights if w > 0]
    for seed in a.seeds:
        started = time.perf_counter()
        checkpoint = Path(f'{a.source_prefix}_seed{seed}_source_final.pt')
        if not checkpoint.exists():
            raise FileNotFoundError(f'Missing teacher checkpoint: {checkpoint}')
        seed_all(seed)
        teacher = ClassicalCNN()
        teacher.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        teacher.eval()
        for param in teacher.parameters():
            param.requires_grad_(False)
        z_train, h_train, t_train, y_train = cache_teacher(teacher, train_part, a.batch_size)
        z_cal, _, t_cal, _ = cache_teacher(teacher, cal_part, a.batch_size)
        z_val, h_val, t_val, y_val = cache_teacher(teacher, val_loader.dataset, a.batch_size)
        mu = torch.cat([z_train, z_cal]).mean(0)
        w, b = teacher.hidden.weight.detach(), teacher.hidden.bias.detach()
        if w.shape != (24, 4) or b.shape != (24,):
            raise ValueError('Expected teacher hidden weight (24,4), bias (24,)')
        mapped_angles = math.pi * torch.tanh(w @ mu + b)
        seed_all(seed + 10000)
        base = HybridQNN()
        base.features.load_state_dict(teacher.features.state_dict())
        base.pre_quantum.load_state_dict(teacher.pre_quantum.state_dict())
        base_adapter = nn.Linear(4, 24)
        base_head = nn.Linear(24, 9)
        ds = TensorDataset(z_train, h_train, t_train.float(), y_train)
        with torch.no_grad():
            teacher_accuracy = (t_val.argmax(dim=1) == y_val).float().mean().item()
        print(f'\n========== SEED {seed} | Teacher accuracy={teacher_accuracy:.2%} ==========', flush=True)
        for init in ['random', 'weight_mapped']:
            for objective, kd_weight in objectives:
                method = f'{objective}_w{kd_weight:g}_{init}'
                model = copy.deepcopy(base)
                adapter = copy.deepcopy(base_adapter)
                head = copy.deepcopy(base_head)
                if init == 'weight_mapped':
                    with torch.no_grad():
                        model.quantum.weights.copy_(mapped_angles.reshape_as(model.quantum.weights))
                optimizer = torch.optim.Adam(
                    list(model.quantum.parameters()) + list(adapter.parameters()) + list(head.parameters()),
                    lr=a.lr
                )
                for epoch in range(1, a.epochs + 1):
                    model.quantum.train(); adapter.train(); head.train()
                    generator = torch.Generator().manual_seed(seed * 10000 + epoch)
                    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=True,
                                        generator=generator, num_workers=0)
                    total_ce = total_repr = total_kd = 0.0
                    for z, h, teacher_logits, y in loader:
                        optimizer.zero_grad(set_to_none=True)
                        q = model.quantum(z)
                        rep = adapter(q)
                        logits = head(rep)
                        ce = F.cross_entropy(logits, y)
                        repr_loss = F.mse_loss(rep, h)
                        # Temperature-scaled KL distillation; T^2 compensates gradient scaling.
                        kd = F.kl_div(
                            F.log_softmax(logits / a.temperature, dim=1),
                            F.softmax(teacher_logits / a.temperature, dim=1),
                            reduction='batchmean'
                        ) * (a.temperature ** 2)
                        if objective == 'representation_guided':
                            loss = ce + a.repr_weight * repr_loss
                        elif objective == 'prediction_guided':
                            loss = ce + kd_weight * kd
                        else:
                            loss = ce
                        loss.backward()
                        optimizer.step()
                        total_ce += ce.item() * len(z)
                        total_repr += repr_loss.item() * len(z)
                        total_kd += kd.item() * len(z)
                    history.append(dict(seed=seed, method=method, epoch=epoch,
                                        train_ce=total_ce / len(ds),
                                        train_repr_mse=total_repr / len(ds),
                                        train_kd=total_kd / len(ds)))
                    if epoch in (1, a.epochs) or epoch % 5 == 0:
                        print(f'  {method:36s} epoch {epoch:2d}: '
                              f'CE={total_ce/len(ds):.5f}, '
                              f'repr_MSE={total_repr/len(ds):.5f}, '
                              f'KD={total_kd/len(ds):.5f}', flush=True)
                q_cal = quantum_features(model, z_cal, a.batch_size)
                q_val = quantum_features(model, z_val, a.batch_size)
                coef = ridge_fit(q_cal, t_cal, a.ridge)
                student_logits = ridge_predict(q_val, coef)
                metrics = score(t_val, student_logits, y_val)
                with torch.no_grad():
                    repr_mse = F.mse_loss(adapter(q_val), h_val).item()
                    trained_head_logits = head(adapter(q_val)).double()
                    trained_head_metrics = score(t_val, trained_head_logits, y_val)
                rows.append(dict(seed=seed, method=method, objective=objective, distill_weight=kd_weight,
                                 initialization=init, representation_val_mse=repr_mse,
                                 **metrics,
                                 trained_head_accuracy=trained_head_metrics['student_accuracy'],
                                 trained_head_agreement=trained_head_metrics['prediction_agreement'],
                                 trained_head_js=trained_head_metrics['js_divergence']))
                print(f'  {method:36s} VALIDATION RIDGE: '
                      f'acc={metrics["student_accuracy"]:.2%}, '
                      f'agree={metrics["prediction_agreement"]:.2%}, '
                      f'JS={metrics["js_divergence"]:.5f}, repr_MSE={repr_mse:.5f}; '
                      f'TRAINED HEAD: acc={trained_head_metrics["student_accuracy"]:.2%}, '
                      f'agree={trained_head_metrics["prediction_agreement"]:.2%}', flush=True)
        write_csv(f'{a.prefix}_summary.csv', rows)
        write_csv(f'{a.prefix}_history.csv', history)
        print(f'  elapsed={time.perf_counter()-started:.1f}s; CSV saved', flush=True)
    print('\nAGGREGATE (mean ± sample SD across seeds; TRAINED HEAD is primary)', flush=True)
    for init in ['random', 'weight_mapped']:
        for objective, kd_weight in objectives:
            method = f'{objective}_w{kd_weight:g}_{init}'
            subset = [r for r in rows if r['method'] == method]
            for key in ['trained_head_accuracy', 'trained_head_agreement', 'trained_head_js',
                        'student_accuracy', 'prediction_agreement']:
                values = np.array([r[key] for r in subset])
                sd = values.std(ddof=1) if len(values) > 1 else float('nan')
                print(f'  {method:36s} {key:24s}: {values.mean():.5f} ± {sd:.5f}')
    print('Training and calibration subsets are disjoint; validation is evaluation only.')
    print('Trained-head metrics are primary; ridge metrics are supplementary.')
    print('The frozen classical teacher feature extractor is shared across all methods.')


if __name__ == '__main__':
    main()

