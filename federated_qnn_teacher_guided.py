#!/usr/bin/env python3
"""Teacher-guided initialization followed by paired five-client plaintext FedAvg.

Pretrained centralized teacher -> frozen CNN and projection; quantum features ->
calibrated 4-to-24 adapter -> copied 24-to-9 teacher classifier.
Compares random vs mapped quantum rotations under the SAME calibration protocol.
Not exact function conversion, not fully federated pretraining, no CKKS/ML-DSA.
Requires the existing client_qnn.py with clone_for_client() support.
"""
import argparse
import copy
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from compare_classical_qnn_multiseed import ClassicalCNN, datasets, seed_all
from model_qnn import HybridQNN
from client_qnn import QNNClient
from server import weighted_fedavg


class TeacherGuidedQNN(nn.Module):
    def __init__(self, teacher):
        super().__init__()
        self.features = copy.deepcopy(teacher.features)
        self.pre_quantum = copy.deepcopy(teacher.pre_quantum)
        self.quantum = HybridQNN().quantum  # fresh simulator; never deepcopy it
        self.adapter = nn.Linear(4, 24)
        self.head = nn.Linear(24, 9)
        for p in self.features.parameters():
            p.requires_grad_(False)
        for p in self.pre_quantum.parameters():
            p.requires_grad_(False)

    def clone_for_client(self):
        clone = TeacherGuidedQNN(self)
        clone.load_state_dict(self.state_dict())
        return clone

    def encode(self, x):
        with torch.no_grad():
            return torch.tanh(self.pre_quantum(self.features(x).flatten(1))) * math.pi

    def forward(self, x):
        return self.head(self.adapter(self.quantum(self.encode(x))))


@torch.no_grad()
def teacher_cache(teacher, subset, batch_size):
    zs, hs = [], []
    teacher.eval()
    for x, _ in DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0):
        z = torch.tanh(teacher.pre_quantum(teacher.features(x).flatten(1))) * math.pi
        h = torch.tanh(teacher.hidden(z))
        zs.append(z.cpu())
        hs.append(h.cpu())
    return torch.cat(zs), torch.cat(hs)


@torch.no_grad()
def calibrate_adapter(model, z, h, batch_size, ridge):
    """Fit affine 4->24 adapter to teacher hidden activations, training images only.

    The teacher head is copied exactly; the quantum representation is not equivalent
    to the teacher hidden layer, so this is only a least-squares approximation.
    """
    model.eval()
    q = torch.cat([model.quantum(part).detach().cpu() for part in z.split(batch_size)])
    q64, h64 = q.double(), h.double()
    X = torch.cat([q64, torch.ones(len(q64), 1, dtype=torch.float64)], dim=1)
    regularizer = torch.diag(torch.tensor([ridge] * 4 + [0.], dtype=torch.float64))
    coefficients = torch.linalg.solve(X.T @ X + regularizer, X.T @ h64)
    model.adapter.weight.copy_(coefficients[:4].T.to(model.adapter.weight.dtype))
    model.adapter.bias.copy_(coefficients[4].to(model.adapter.bias.dtype))
    mse = nn.functional.mse_loss(model.adapter(q), h).item()
    return mse


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    n = correct = 0
    loss_total = 0.0
    for x, y in loader:
        y = y.reshape(-1).long()
        out = model(x)
        loss_total += nn.functional.cross_entropy(out, y).item() * len(y)
        correct += (out.argmax(1) == y).sum().item()
        n += len(y)
    return loss_total / n, 100.0 * correct / n


def make_clients(subset, args, round_number):
    partitions = np.array_split(np.arange(len(subset)), args.clients)
    clients = []
    for cid, idx in enumerate(partitions, start=1):
        generator = torch.Generator().manual_seed(args.seed * 100000 + round_number * 100 + cid)
        loader = DataLoader(Subset(subset, idx.tolist()), batch_size=args.batch_size,
                            shuffle=True, generator=generator, num_workers=0)
        clients.append(QNNClient(cid, loader, learning_rate=args.lr,
                                 local_epochs=args.local_epochs))
    return clients


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--data-seed', type=int, default=42)
    ap.add_argument('--train-size', type=int, default=1000)
    ap.add_argument('--val-size', type=int, default=200)
    ap.add_argument('--clients', type=int, default=5)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--rounds', type=int, default=1)
    ap.add_argument('--local-epochs', type=int, default=1)
    ap.add_argument('--lr', type=float, default=0.003)
    ap.add_argument('--ridge', type=float, default=1.0)
    ap.add_argument('--calibration-size', type=int, default=300)
    ap.add_argument('--source-prefix', default='experiment6_5k')
    ap.add_argument('--prefix', default='federated_qnn_guided_smoke')
    args = ap.parse_args()
    if min(args.train_size, args.val_size, args.clients, args.batch_size,
           args.rounds, args.local_epochs, args.calibration_size) <= 0:
        ap.error('All sizes, rounds, and epochs must be positive')
    if args.lr <= 0 or args.ridge <= 0:
        ap.error('Learning rate and ridge regularization must be positive')
    if args.calibration_size >= args.train_size or args.clients > args.train_size - args.calibration_size:
        ap.error('Need calibration-size < train-size and at least one FL image per client')
    torch.set_num_threads(2)
    seed_all(args.seed)
    all_train, val_loader, _, _ = datasets(args.data_seed, args.train_size,
                                            args.val_size, args.batch_size)
    # Disjoint calibration/FL samples, both within official PathMNIST training split.
    fl_count = args.train_size - args.calibration_size
    fl_subset = Subset(all_train, list(range(fl_count)))
    calibration_subset = Subset(all_train, list(range(fl_count, args.train_size)))

    ckpt = Path(f'{args.source_prefix}_seed{args.seed}_source_final.pt')
    if not ckpt.is_file():
        raise FileNotFoundError(f'Missing pretrained teacher checkpoint: {ckpt}')
    teacher = ClassicalCNN()
    teacher.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    z_cal, h_cal = teacher_cache(teacher, calibration_subset, args.batch_size)
    z_fl, _ = teacher_cache(teacher, fl_subset, args.batch_size)
    mu = torch.cat([z_fl, z_cal]).mean(0)
    mapped_angles = math.pi * torch.tanh(teacher.hidden.weight.detach() @ mu
                                        + teacher.hidden.bias.detach())
    seed_all(args.seed + 10000)
    base = TeacherGuidedQNN(teacher)
    models = {'random': base.clone_for_client(), 'mapped': base.clone_for_client()}
    with torch.no_grad():
        models['mapped'].quantum.weights.copy_(mapped_angles.reshape_as(models['mapped'].quantum.weights))
    assert torch.allclose(models['mapped'].quantum.weights.flatten(), mapped_angles, atol=1e-6)
    assert all(not p.requires_grad for p in base.features.parameters())
    assert all(not p.requires_grad for p in base.pre_quantum.parameters())

    print(f'Teacher: {ckpt}; seed={args.seed}; FL images={fl_count}; '
          f'calibration images={args.calibration_size}; validation={args.val_size}', flush=True)
    print(f'Mapped angle norm={mapped_angles.norm().item():.5f}', flush=True)
    rows = []
    for method, model in models.items():
        with torch.no_grad():
            model.head.load_state_dict(teacher.classifier.state_dict())
        mse = calibrate_adapter(model, z_cal, h_cal, args.batch_size, args.ridge)
        loss, acc = evaluate(model, val_loader)
        rows.append(dict(round=0, method=method, val_loss=loss,
                         val_accuracy=acc, calibration_mse=mse, seconds=0.0))
        print(f'{method:7s} calibrated: repr_mse={mse:.6f}; '
              f'round 0 val={acc:.2f}%', flush=True)

    for rnd in range(1, args.rounds + 1):
        for method, model in models.items():
            start = time.perf_counter()
            results = [client.train(model, torch.device('cpu'))
                       for client in make_clients(fl_subset, args, rnd)]
            model.load_state_dict(weighted_fedavg(results))
            loss, acc = evaluate(model, val_loader)
            elapsed = time.perf_counter() - start
            rows.append(dict(round=rnd, method=method, val_loss=loss,
                             val_accuracy=acc, calibration_mse='', seconds=elapsed))
            print(f'{method:7s} round {rnd}/{args.rounds}: '
                  f'val={acc:.2f}% time={elapsed:.1f}s', flush=True)

    history = Path(f'{args.prefix}_history.csv')
    with history.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for method, model in models.items():
        torch.save(model.state_dict(), f'{args.prefix}_{method}_final.pt')
    print(f'Finished: {history}; plaintext FedAvg only.', flush=True)


if __name__ == '__main__':
    main()

