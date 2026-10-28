#!/usr/bin/env python3
"""Experiment 3 pilot: classical vs 4-output classical vs random/mapped QNN.

Run beside compare_classical_qnn_multiseed.py and model_qnn.py.
Validation-only pilot: no test-set evaluation or test-informed selection.
"""
import argparse
import copy
import csv
import math
import time
import torch
from torch import nn
from torch.utils.data import DataLoader
from model_qnn import HybridQNN
from compare_classical_qnn_multiseed import ClassicalCNN, datasets, evaluate, seed_all, train_epoch


class MatchedClassicalCNN(nn.Module):
    """Same 4->4 interface and 4->9 head as QNN; 20 classical vs 24 quantum-layer parameters."""
    def __init__(self):
        super().__init__()
        source = HybridQNN()
        self.features = source.features
        self.pre_quantum = source.pre_quantum
        self.hidden = nn.Linear(4, 4)
        self.classifier = nn.Linear(4, 9)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = torch.tanh(self.pre_quantum(x)) * torch.pi
        x = torch.tanh(self.hidden(x))
        return self.classifier(x)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--data-seed', type=int, default=42)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--train-size', type=int, default=1000)
    ap.add_argument('--val-size', type=int, default=200)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=.001)
    ap.add_argument('--prefix', default='experiment3_seed42')
    args = ap.parse_args()
    torch.set_num_threads(1)
    train_subset, val_loader, _, _ = datasets(args.data_seed, args.train_size,
                                                args.val_size, args.batch_size)

    def epoch_loader(epoch):
        g = torch.Generator().manual_seed(args.seed * 10000 + epoch)
        return DataLoader(train_subset, batch_size=args.batch_size, shuffle=True,
                          generator=g, num_workers=0)

    # Train source network first; its learned representation is transferred to all replacements.
    seed_all(args.seed)
    source = ClassicalCNN()
    source_opt = torch.optim.Adam(source.parameters(), lr=args.lr)
    source_best = None
    source_best_acc, source_best_loss = -1., float('inf')
    source_history = []
    source_train_seconds = 0.
    print(f'Seed={args.seed}, train={args.train_size}, validation={args.val_size}', flush=True)
    print('Training classical source/reference CNN...', flush=True)
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        tr_loss, tr_acc, _ = train_epoch(source, epoch_loader(epoch), source_opt)
        source_train_seconds += time.perf_counter() - t0
        va_loss, va_acc = evaluate(source, val_loader)
        source_history.append(dict(seed=args.seed, model='classical_reference', epoch=epoch,
            train_loss=tr_loss, train_accuracy=tr_acc, val_loss=va_loss,
            val_accuracy=va_acc, quantum_gradient_norm='',
            cumulative_train_seconds=source_train_seconds))
        if va_acc > source_best_acc or (va_acc == source_best_acc and va_loss < source_best_loss):
            source_best_acc, source_best_loss = va_acc, va_loss
            source_best = {k: v.detach().cpu().clone() for k,v in source.state_dict().items()}
        if epoch in (1, 10, 20, 30, args.epochs):
            print(f'  epoch {epoch}: val={va_acc:.2%} best={source_best_acc:.2%}', flush=True)
    # Transfer from final pretrained source, as in Experiment 2. Reference best checkpoint
    # is saved separately and not used for the initialization.
    final_source = copy.deepcopy(source)
    source.load_state_dict(source_best)
    torch.save(source_best, f'{args.prefix}_classical_reference_best.pt')

    seed_all(args.seed + 20000)
    matched = MatchedClassicalCNN()
    seed_all(args.seed + 10000)
    qnn_initial = HybridQNN()
    for model in (matched, qnn_initial):
        model.features.load_state_dict(final_source.features.state_dict())
        model.pre_quantum.load_state_dict(final_source.pre_quantum.state_dict())
    mapped = copy.deepcopy(qnn_initial)
    with torch.no_grad():
        angles = math.pi * torch.tanh(final_source.hidden.bias.detach())
        mapped.quantum.weights.copy_(angles.reshape_as(mapped.quantum.weights))
    models = [('classical_matched', matched), ('hybrid_random', qnn_initial),
              ('hybrid_mapped_1p0', mapped)]

    histories = source_history
    summaries = [dict(seed=args.seed, model='classical_reference',
                      parameters=count_parameters(source), best_val_accuracy=source_best_acc,
                      best_val_loss=source_best_loss, train_seconds=source_train_seconds,
                      checkpoint=f'{args.prefix}_classical_reference_best.pt')]
    for name, model in models:
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        best_acc, best_loss, best_state, best_epoch = -1., float('inf'), None, 0
        elapsed = 0.
        print(f'\n{name}: {count_parameters(model)} parameters', flush=True)
        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            tr_loss, tr_acc, q_grad = train_epoch(model, epoch_loader(epoch), opt)
            elapsed += time.perf_counter() - t0
            va_loss, va_acc = evaluate(model, val_loader)
            histories.append(dict(seed=args.seed, model=name, epoch=epoch,
                train_loss=tr_loss, train_accuracy=tr_acc, val_loss=va_loss,
                val_accuracy=va_acc, quantum_gradient_norm=q_grad,
                cumulative_train_seconds=elapsed))
            if va_acc > best_acc or (va_acc == best_acc and va_loss < best_loss):
                best_acc, best_loss, best_epoch = va_acc, va_loss, epoch
                best_state = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if epoch in (1, 10, 20, 30, args.epochs):
                print(f'  epoch {epoch}: val={va_acc:.2%} best={best_acc:.2%} '
                      f'grad={q_grad:.4g}', flush=True)
        checkpoint = f'{args.prefix}_{name}_best.pt'
        torch.save(best_state, checkpoint)
        summaries.append(dict(seed=args.seed, model=name,
            parameters=count_parameters(model), best_epoch=best_epoch,
            best_val_accuracy=best_acc, best_val_loss=best_loss,
            train_seconds=elapsed, checkpoint=checkpoint))
        print(f'BEST {name}: epoch={best_epoch}, val={best_acc:.2%}, '
              f'train={elapsed:.1f}s', flush=True)

    for suffix, rows in [('history', histories), ('summary', summaries)]:
        path = f'{args.prefix}_{suffix}.csv'
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print('Saved:', path, flush=True)
    print('Pilot uses validation only. Do not select methods based on the test set.', flush=True)
    print('Note: matched classical hidden layer has 20 parameters; QNN has 24.', flush=True)
    print('Note: classical source training time excludes its later reuse as initialization.', flush=True)


if __name__ == '__main__':
    main()

