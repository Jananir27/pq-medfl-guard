#!/usr/bin/env python3
"""PathMNIST QNN angle-scale ablation; selection uses validation only.
Place beside compare_classical_qnn_multiseed.py, model_qnn.py, config.py.
"""
import argparse
import copy
import csv
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from model_qnn import HybridQNN
from compare_classical_qnn_multiseed import (ClassicalCNN, datasets, evaluate,
                                              seed_all, train_epoch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=43)
    ap.add_argument('--data-seed', type=int, default=42)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--train-size', type=int, default=1000)
    ap.add_argument('--val-size', type=int, default=200)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--prefix', default='qnn_angle_seed43')
    args = ap.parse_args()
    torch.set_num_threads(1)
    train_subset, val_loader, _, _ = datasets(args.data_seed, args.train_size,
                                               args.val_size, args.batch_size)
    print(f'Seed={args.seed}; {len(train_subset)} train / {args.val_size} validation', flush=True)

    def loader_for(epoch):
        g = torch.Generator().manual_seed(args.seed * 10000 + epoch)
        return DataLoader(train_subset, batch_size=args.batch_size,
                          shuffle=True, generator=g, num_workers=0)

    seed_all(args.seed)
    classical = ClassicalCNN()
    classical_opt = torch.optim.Adam(classical.parameters(), lr=args.lr)
    print('Training classical source model...', flush=True)
    for epoch in range(1, args.epochs + 1):
        train_epoch(classical, loader_for(epoch), classical_opt)
        if epoch in (1, 10, 20, 30, args.epochs):
            loss, acc = evaluate(classical, val_loader)
            print(f'  classical epoch {epoch}: val={acc:.2%} loss={loss:.4f}', flush=True)

    seed_all(args.seed + 10000)
    initial = HybridQNN()
    with torch.no_grad():
        initial.features.load_state_dict(classical.features.state_dict())
        initial.pre_quantum.load_state_dict(classical.pre_quantum.state_dict())
    source = classical.hidden.bias.detach().clone()
    strategies = [('random', None), ('mapped_1p0', 1.0),
                  ('mapped_0p5', 0.5), ('mapped_0p25', 0.25)]
    history_path = f'{args.prefix}_history.csv'
    summary_path = f'{args.prefix}_summary.csv'
    with open(history_path, 'w', newline='') as hf, open(summary_path, 'w', newline='') as sf:
        hw = csv.DictWriter(hf, fieldnames=['seed', 'strategy', 'epoch', 'train_accuracy',
             'train_loss', 'val_accuracy', 'val_loss', 'quantum_gradient_norm', 'train_seconds'])
        sw = csv.DictWriter(sf, fieldnames=['seed', 'strategy', 'initial_angle_norm',
             'initial_angle_min', 'initial_angle_max', 'initial_val_accuracy',
             'initial_val_loss', 'best_epoch', 'best_val_accuracy', 'best_val_loss',
             'last_val_accuracy', 'train_seconds', 'checkpoint'])
        hw.writeheader(); sw.writeheader()
        for name, scale in strategies:
            model = copy.deepcopy(initial)
            with torch.no_grad():
                if scale is not None:
                    angles = scale * math.pi * torch.tanh(source)
                    model.quantum.weights.copy_(angles.reshape_as(model.quantum.weights))
            a = model.quantum.weights.detach()
            initial_loss, initial_acc = evaluate(model, val_loader)
            print(f'\n{name}: angle norm={a.norm().item():.4f}, range='
                  f'[{a.min().item():.4f},{a.max().item():.4f}], '
                  f'initial val={initial_acc:.2%}, loss={initial_loss:.4f}', flush=True)
            opt = torch.optim.Adam(model.parameters(), lr=args.lr)
            best_acc, best_loss, best_epoch, best_state = -1.0, float('inf'), 0, None
            elapsed_sum = 0.0
            for epoch in range(1, args.epochs + 1):
                start = time.perf_counter()
                tr_loss, tr_acc, grad = train_epoch(model, loader_for(epoch), opt)
                elapsed_sum += time.perf_counter() - start
                val_loss, val_acc = evaluate(model, val_loader)
                hw.writerow(dict(seed=args.seed, strategy=name, epoch=epoch,
                    train_accuracy=tr_acc, train_loss=tr_loss, val_accuracy=val_acc,
                    val_loss=val_loss, quantum_gradient_norm=grad,
                    train_seconds=elapsed_sum))
                if val_acc > best_acc or (val_acc == best_acc and val_loss < best_loss):
                    best_acc, best_loss, best_epoch = val_acc, val_loss, epoch
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in model.state_dict().items()}
                if epoch in (1, 5, 10, 20, 30, args.epochs):
                    print(f'  epoch {epoch:>2}: train={tr_acc:.2%} val={val_acc:.2%} '
                          f'best={best_acc:.2%} q_grad={grad:.4f}', flush=True)
            checkpoint = f'{args.prefix}_{name}_best.pt'
            torch.save(best_state, checkpoint)
            sw.writerow(dict(seed=args.seed, strategy=name,
                initial_angle_norm=a.norm().item(), initial_angle_min=a.min().item(),
                initial_angle_max=a.max().item(), initial_val_accuracy=initial_acc,
                initial_val_loss=initial_loss, best_epoch=best_epoch,
                best_val_accuracy=best_acc, best_val_loss=best_loss,
                last_val_accuracy=val_acc, train_seconds=elapsed_sum,
                checkpoint=checkpoint))
            hf.flush(); sf.flush()
            print(f'BEST {name}: epoch={best_epoch}, val={best_acc:.2%}', flush=True)
    print(f'\nSaved: {history_path}, {summary_path}, best checkpoints.', flush=True)
    print('No test-set evaluation: select scale on validation; confirm on new seeds.', flush=True)


if __name__ == '__main__':
    main()

