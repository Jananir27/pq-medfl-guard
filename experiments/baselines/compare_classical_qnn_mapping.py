#!/usr/bin/env python3
"""Controlled centralized PathMNIST comparison: classical, random QNN, mapped QNN."""
import argparse
import copy
import csv
import random
import time
from pathlib import Path

import medmnist
import numpy as np
import torch
from medmnist import INFO
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from model_qnn import HybridQNN
from config import DATA_FLAG, NUM_CLASSES


class ClassicalCNN(nn.Module):
    """Classical reference with a 24-unit hidden layer for rotation initialization."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.pre_quantum = nn.Linear(16 * 7 * 7, 4)
        self.hidden = nn.Linear(4, 24)
        self.classifier = nn.Linear(24, NUM_CLASSES)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = torch.tanh(self.pre_quantum(x)) * torch.pi
        x = torch.tanh(self.hidden(x))
        return self.classifier(x)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loaders(seed, train_size, val_size, batch_size):
    info = INFO[DATA_FLAG]
    cls = getattr(medmnist, info['python_class'])
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])
    train_ds = cls(split='train', transform=tfm, download=True)
    val_ds = cls(split='val', transform=tfm, download=True)
    if train_size > len(train_ds) or val_size > len(val_ds):
        raise ValueError('Requested subset exceeds available data split')
    train_idx = np.random.default_rng(seed).permutation(len(train_ds))[:train_size].tolist()
    val_idx = np.random.default_rng(seed + 1).permutation(len(val_ds))[:val_size].tolist()
    train_subset = Subset(train_ds, train_idx)
    val_subset = Subset(val_ds, val_idx)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_subset, val_loader


def train_epoch(model, loader, optimizer, device):
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    total_loss, total, correct = 0.0, 0, 0
    grad_sum, grad_n = 0.0, 0
    for x, y in loader:
        x = x.to(device)
        y = y.view(-1).long().to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        if isinstance(model, HybridQNN):
            grad = model.quantum.weights.grad
            if grad is not None:
                grad_sum += float(grad.detach().norm())
                grad_n += 1
        optimizer.step()
        bs = y.numel()
        total += bs
        total_loss += loss.item() * bs
        correct += (logits.argmax(1) == y).sum().item()
    return total_loss / total, correct / total, (grad_sum / grad_n if grad_n else float('nan'))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss, total, correct = 0.0, 0, 0
    loss_fn = nn.CrossEntropyLoss()
    for x, y in loader:
        x = x.to(device)
        y = y.view(-1).long().to(device)
        logits = model(x)
        bs = y.numel()
        total += bs
        total_loss += loss_fn(logits, y).item() * bs
        correct += (logits.argmax(1) == y).sum().item()
    return total_loss / total, correct / total


def train_model(name, model, train_subset, val_loader, args, writer):
    model.to('cpu')  # default.qubit is CPU-based; use same hardware for all models
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'\n{name}: {n_params} trainable parameters', flush=True)
    total_seconds = 0.0
    for epoch in range(1, args.epochs + 1):
        # Same seed/order for every model and epoch, independent of model initialization.
        g = torch.Generator().manual_seed(args.seed + epoch)
        train_loader = DataLoader(train_subset, batch_size=args.batch_size,
                                  shuffle=True, generator=g, num_workers=0)
        start = time.perf_counter()
        train_loss, train_acc, grad_norm = train_epoch(model, train_loader, optimizer, 'cpu')
        elapsed = time.perf_counter() - start
        total_seconds += elapsed
        val_loss, val_acc = evaluate(model, val_loader, 'cpu')
        writer.writerow({
            'model': name, 'epoch': epoch, 'parameters': n_params,
            'train_loss': f'{train_loss:.8f}', 'train_accuracy': f'{train_acc:.8f}',
            'val_loss': f'{val_loss:.8f}', 'val_accuracy': f'{val_acc:.8f}',
            'train_seconds': f'{elapsed:.5f}', 'cumulative_train_seconds': f'{total_seconds:.5f}',
            'quantum_gradient_norm': f'{grad_norm:.8g}',
        })
        print(f'{name} epoch {epoch}/{args.epochs}: train={train_acc:.2%} '
              f'val={val_acc:.2%} val_loss={val_loss:.4f} '
              f'train_time={elapsed:.2f}s q_grad={grad_norm:.4g}', flush=True)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--train-size', type=int, default=1000)
    parser.add_argument('--val-size', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--prefix', default='classical_qnn_mapping')
    args = parser.parse_args()
    if args.epochs < 1 or args.train_size < 1 or args.val_size < 1:
        parser.error('epochs, train-size, and val-size must be positive')
    if DATA_FLAG != 'pathmnist' or NUM_CLASSES != 9:
        parser.error('This comparison script expects pathmnist and 9 classes')
    seed_everything(args.seed)
    train_subset, val_loader = make_loaders(args.seed, args.train_size,
                                            args.val_size, args.batch_size)
    print(f'Data: {args.train_size} PathMNIST train, {args.val_size} validation; '
          'using official distinct train/val splits', flush=True)
    csv_path = Path(args.prefix + '_history.csv')
    fields = ['model', 'epoch', 'parameters', 'train_loss', 'train_accuracy',
              'val_loss', 'val_accuracy', 'train_seconds', 'cumulative_train_seconds',
              'quantum_gradient_norm']
    with csv_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        seed_everything(args.seed)
        classical = ClassicalCNN()
        classical = train_model('classical_cnn', classical, train_subset,
                                val_loader, args, writer)
        torch.save(classical.state_dict(), args.prefix + '_classical.pt')

        # Identical hybrid initialization for both variants, including classical components.
        seed_everything(args.seed + 10)
        random_qnn = HybridQNN()
        mapped_qnn = copy.deepcopy(random_qnn)
        with torch.no_grad():
            # Copy compatible pretrained CNN and input projection parameters to BOTH models.
            for hybrid in (random_qnn, mapped_qnn):
                hybrid.features.load_state_dict(classical.features.state_dict())
                hybrid.pre_quantum.load_state_dict(classical.pre_quantum.state_dict())
            # Pretrained classical hidden biases supply exactly 24 rotation angles.
            # This is a heuristic initialization, not function-preserving conversion.
            source = classical.hidden.bias.detach().clone()
            mapped = torch.pi * torch.tanh(source).reshape_as(mapped_qnn.quantum.weights)
            mapped_qnn.quantum.weights.copy_(mapped)
        print('Quantum initialization: random versus pi*tanh(pretrained hidden biases)',
              flush=True)
        print('Initial quantum angle norm: random=',
              float(random_qnn.quantum.weights.norm()),
              'mapped=', float(mapped_qnn.quantum.weights.norm()), flush=True)
        random_qnn = train_model('hybrid_random', random_qnn, train_subset,
                                 val_loader, args, writer)
        torch.save(random_qnn.state_dict(), args.prefix + '_hybrid_random.pt')
        mapped_qnn = train_model('hybrid_mapped', mapped_qnn, train_subset,
                                 val_loader, args, writer)
        torch.save(mapped_qnn.state_dict(), args.prefix + '_hybrid_mapped.pt')
    print(f'\nSaved: {csv_path}, and three model .pt checkpoints', flush=True)
    print('LIMITATIONS: centralized training; single seed; mapped bias heuristic; '
          'classical model differs architecturally and in parameter count.', flush=True)


if __name__ == '__main__':
    main()

