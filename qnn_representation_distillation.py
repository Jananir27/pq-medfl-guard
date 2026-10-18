#!/usr/bin/env python3
"""Week 4 Day 3: teacher-hidden distillation, then 5-client FedAvg.
No test-set evaluation; training data only for distillation.
"""
import argparse, copy, csv, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import medmnist
from medmnist import INFO
from torchvision import transforms
from compare_classical_qnn_multiseed import ClassicalCNN, datasets, seed_all
from federated_qnn_teacher_guided import TeacherGuidedQNN, evaluate, teacher_cache, calibrate_adapter


def full_validation(batch_size):
    cls = getattr(medmnist, INFO['pathmnist']['python_class'])
    tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5]*3, [0.5]*3)])
    ds = cls(split='val', transform=tfm, download=True)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0), len(ds)


def init_student(teacher, train, seed, batch_size, calibration_size, ridge):
    # Match original paired experiment initialization and calibration.
    calibration = Subset(train, range(calibration_size))
    zcal, hcal = teacher_cache(teacher, calibration, batch_size)
    zall, _ = teacher_cache(teacher, train, batch_size)
    mu = zall.mean(0)
    angles = math.pi * torch.tanh(teacher.hidden.weight.detach() @ mu + teacher.hidden.bias.detach())
    seed_all(seed + 10000)
    base = TeacherGuidedQNN(teacher)
    model = base.clone_for_client()
    with torch.no_grad():
        model.quantum.weights.copy_(angles.reshape_as(model.quantum.weights))
        model.head.load_state_dict(teacher.classifier.state_dict())
    mse = calibrate_adapter(model, zcal, hcal, batch_size, ridge)
    return model, mse


def distill(model, teacher, train, epochs, batch_size, lr, seed):
    # Keep the classifier head at its teacher initialization during representation distillation.
    # The quantum circuit and 4->24 adapter learn the teacher's tanh-activated hidden output.
    for p in model.head.parameters():
        p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=lr)
    generator = torch.Generator().manual_seed(seed + 30000)
    loader = DataLoader(train, batch_size=batch_size, shuffle=True, generator=generator, num_workers=0)
    teacher.eval()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0; count = 0
        for images, _ in loader:
            with torch.no_grad():
                z = model.encode(images)
                target = torch.tanh(teacher.hidden(z))
            output = model.adapter(model.quantum(z))
            loss = F.mse_loss(torch.tanh(output), target)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total += loss.item() * len(images); count += len(images)
        print(f'distillation seed={seed} epoch={epoch}/{epochs} hidden_mse={total/count:.8f}', flush=True)
    for p in model.head.parameters():
        p.requires_grad_(True)


def federated_train(model, train, val_loader, seed, rounds, local_epochs, batch_size, lr, output_prefix):
    history = []
    splits = np.array_split(np.arange(len(train)), 5)
    for rnd in range(1, rounds + 1):
        start = time.perf_counter()
        states, counts = [], []
        for cid, ids in enumerate(splits, 1):
            local = model.clone_for_client()
            local.train()
            optimizer = torch.optim.Adam((p for p in local.parameters() if p.requires_grad), lr=lr)
            gen = torch.Generator().manual_seed(seed * 100000 + rnd * 100 + cid)
            loader = DataLoader(Subset(train, ids.tolist()), batch_size=batch_size, shuffle=True,
                                generator=gen, num_workers=0)
            for _ in range(local_epochs):
                for x, y in loader:
                    y = y.reshape(-1).long()
                    optimizer.zero_grad()
                    loss = F.cross_entropy(local(x), y)
                    loss.backward(); optimizer.step()
            states.append({k: v.detach().clone() for k, v in local.state_dict().items()})
            counts.append(len(ids))
        with torch.no_grad():
            weights = [n/sum(counts) for n in counts]
            avg = {}
            for k in states[0]:
                if states[0][k].is_floating_point():
                    avg[k] = sum(s[k] * w for s, w in zip(states, weights))
                else:
                    avg[k] = states[0][k].clone()
            model.load_state_dict(avg, strict=True)
        loss, acc = evaluate(model, val_loader)
        history.append(dict(seed=seed, round=rnd, loss=loss, accuracy_percent=acc,
                            seconds=time.perf_counter()-start))
        print(f'seed={seed} round={rnd}/{rounds} full_val={acc:.4f}% loss={loss:.6f}', flush=True)
    torch.save(model.state_dict(), f'{output_prefix}_seed{seed}_fedavg.pt')
    return history


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--teacher-checkpoint', default='experiment6_5k_seed42_source_final.pt')
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 2026])
    p.add_argument('--data-seed', type=int, default=42)
    p.add_argument('--train-size', type=int, default=1000)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--calibration-size', type=int, default=300)
    p.add_argument('--ridge', type=float, default=1.0)
    p.add_argument('--distill-epochs', type=int, default=20)
    p.add_argument('--distill-lr', type=float, default=0.003)
    p.add_argument('--rounds', type=int, default=10)
    p.add_argument('--local-epochs', type=int, default=2)
    p.add_argument('--lr', type=float, default=0.003)
    p.add_argument('--prefix', default='qnn_day3_distill')
    a = p.parse_args()
    torch.set_num_threads(2)
    seed_all(a.data_seed)
    train, _, _, _ = datasets(a.data_seed, a.train_size, 200, a.batch_size)
    val_loader, nval = full_validation(a.batch_size)
    teacher = ClassicalCNN()
    teacher.load_state_dict(torch.load(a.teacher_checkpoint, map_location='cpu', weights_only=True), strict=True)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad_(False)
    print(f'train={len(train)} official_validation={nval}', flush=True)
    rows, summary = [], []
    for seed in a.seeds:
        model, mse = init_student(teacher, train, seed, a.batch_size, a.calibration_size, a.ridge)
        initial_loss, initial_acc = evaluate(model, val_loader)
        print(f'seed={seed} stage=initial calibration_mse={mse} full_val={initial_acc:.4f}%', flush=True)
        distill(model, teacher, train, a.distill_epochs, a.batch_size, a.distill_lr, seed)
        distilled_loss, distilled_acc = evaluate(model, val_loader)
        torch.save(model.state_dict(), f'{a.prefix}_seed{seed}_distilled.pt')
        print(f'seed={seed} stage=distilled full_val={distilled_acc:.4f}%', flush=True)
        hist = federated_train(model, train, val_loader, seed, a.rounds, a.local_epochs,
                               a.batch_size, a.lr, a.prefix)
        rows.extend(hist)
        summary.append(dict(seed=seed, initial_accuracy=initial_acc,
                            distilled_accuracy=distilled_acc, final_accuracy=hist[-1]['accuracy_percent']))
    with open(f'{a.prefix}_history.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    with open(f'{a.prefix}_summary.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    for stage in ('initial_accuracy', 'distilled_accuracy', 'final_accuracy'):
        vals = np.array([s[stage] for s in summary])
        print(f'FINAL {stage}: {vals.mean():.4f}% +/- {vals.std(ddof=1):.4f} pp', flush=True)
    print(f'Saved {a.prefix}_summary.csv and {a.prefix}_history.csv', flush=True)

if __name__ == '__main__':
    main()

