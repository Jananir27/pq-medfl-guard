#!/usr/bin/env python3
"""One-time official PathMNIST test evaluation of fixed Week 3/4 checkpoints.
Do not use test results for model selection or hyperparameter tuning.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import medmnist
from medmnist import INFO
from compare_classical_qnn_multiseed import ClassicalCNN, seed_all
from federated_qnn_teacher_guided import TeacherGuidedQNN


def write_csv(path, rows, fields):
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def collect(model, loader, teacher=False):
    model.eval()
    actual, predicted = [], []
    with torch.no_grad():
        for x, y in loader:
            if teacher:
                logits = model(x)
            else:
                logits = model.head(model.adapter(model.quantum(x)))
            actual.extend(y.reshape(-1).long().tolist())
            predicted.extend(logits.argmax(1).tolist())
    return np.asarray(actual, dtype=int), np.asarray(predicted, dtype=int)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--teacher-checkpoint', default='experiment6_5k_seed42_source_final.pt')
    p.add_argument('--original-prefix', default='qnn_paired_10rounds')
    p.add_argument('--distilled-prefix', default='qnn_distill_week4')
    p.add_argument('--supervised-prefix', default='qnn_supervised_warmup_week4')
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 2026])
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--output-prefix', default='qnn_day5_official_test')
    args = p.parse_args()
    torch.set_num_threads(2)
    seed_all(42)
    tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5]*3, [0.5]*3)])
    cls = getattr(medmnist, INFO['pathmnist']['python_class'])
    test = cls(split='test', transform=tfm, download=True)
    test_loader = DataLoader(test, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f'Official PathMNIST TEST samples={len(test)}', flush=True)

    teacher = ClassicalCNN()
    teacher.load_state_dict(torch.load(args.teacher_checkpoint, map_location='cpu', weights_only=True), strict=True)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad_(False)

    # Cache teacher bottleneck features once, avoiding repeated CNN computation.
    zs, ys = [], []
    with torch.no_grad():
        for x, y in test_loader:
            z = torch.tanh(teacher.pre_quantum(teacher.features(x).flatten(1))) * torch.pi
            zs.append(z.cpu())
            ys.append(y.reshape(-1).long().cpu())
    z_all = torch.cat(zs)
    y_all = torch.cat(ys).numpy()
    z_loader = DataLoader(torch.utils.data.TensorDataset(z_all, torch.from_numpy(y_all)),
                          batch_size=args.batch_size, shuffle=False, num_workers=0)

    results, recalls, confusions = [], [], []
    methods = [('original_plaintext', args.original_prefix, 'plaintext'),
               ('distilled', args.distilled_prefix, 'fedavg'),
               ('supervised_warmup', args.supervised_prefix, 'final')]

    def record(method, seed, y_true, y_pred, checkpoint):
        if not np.array_equal(y_true, y_all):
            raise RuntimeError('Test example order mismatch')
        accuracy = 100 * np.mean(y_true == y_pred)
        results.append(dict(method=method, seed=seed, test_samples=len(y_true),
                            accuracy_percent=accuracy, checkpoint=checkpoint))
        print(f'method={method:20s} seed={str(seed):5s} test_accuracy={accuracy:.4f}%', flush=True)
        num_classes = len(INFO['pathmnist']['label'])
        cm = np.zeros((num_classes, num_classes), dtype=np.int64)
        np.add.at(cm, (y_true, y_pred), 1)
        for c in range(num_classes):
            support = int(cm[c].sum())
            recalls.append(dict(method=method, seed=seed, class_id=c, support=support,
                                correct=int(cm[c, c]), recall_percent=100 * cm[c, c] / support if support else float('nan')))
            for predicted in range(num_classes):
                confusions.append(dict(method=method, seed=seed, true_class=c,
                                       predicted_class=predicted, count=int(cm[c, predicted])))

    # Teacher is evaluated once; its weights are identical for all seeds.
    yt, yp = collect(teacher, test_loader, teacher=True)
    record('classical_teacher', 'fixed', yt, yp, args.teacher_checkpoint)

    for method, prefix, suffix in methods:
        for seed in args.seeds:
            path = Path(f'{prefix}_seed{seed}_{suffix}.pt')
            if not path.is_file():
                raise FileNotFoundError(f'Missing checkpoint: {path}')
            model = TeacherGuidedQNN(teacher)  # fresh quantum simulator for each checkpoint
            state = torch.load(path, map_location='cpu', weights_only=True)
            model.load_state_dict(state, strict=True)
            y_true, y_pred = collect(model, z_loader)
            record(method, seed, y_true, y_pred, str(path))
            del model

    write_csv(f'{args.output_prefix}_accuracy.csv', results,
              ['method', 'seed', 'test_samples', 'accuracy_percent', 'checkpoint'])
    write_csv(f'{args.output_prefix}_class_recall.csv', recalls,
              ['method', 'seed', 'class_id', 'support', 'correct', 'recall_percent'])
    write_csv(f'{args.output_prefix}_confusion.csv', confusions,
              ['method', 'seed', 'true_class', 'predicted_class', 'count'])
    for method, _, _ in methods:
        a = np.array([r['accuracy_percent'] for r in results if r['method'] == method])
        print(f'FINAL {method}: {a.mean():.4f}% +/- {a.std(ddof=1) if len(a)>1 else 0:.4f} pp sample SD', flush=True)
    print('Saved accuracy, class_recall, confusion CSVs', flush=True)


if __name__ == '__main__':
    main()

