#!/usr/bin/env python3
"""Evaluate paired teacher-guided QNN checkpoints on full official PathMNIST validation."""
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
from federated_qnn_teacher_guided import TeacherGuidedQNN, evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--teacher-checkpoint', type=Path, default=Path('experiment6_5k_seed42_source_final.pt'))
    p.add_argument('--prefix', default='qnn_paired_10rounds')
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 2026])
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--output', type=Path, default=Path('qnn_full_validation_results.csv'))
    args = p.parse_args()
    torch.set_num_threads(2)
    seed_all(42)
    tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5]*3, [0.5]*3)])
    cls = getattr(medmnist, INFO['pathmnist']['python_class'])
    val = cls(split='val', transform=tfm, download=True)
    loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f'Official PathMNIST validation images: {len(val)}', flush=True)
    teacher = ClassicalCNN()
    teacher.load_state_dict(torch.load(args.teacher_checkpoint, map_location='cpu', weights_only=True), strict=True)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad_(False)
    rows = []
    for seed in args.seeds:
        states = {}
        for method in ('plaintext', 'ckks'):
            path = Path(f'{args.prefix}_seed{seed}_{method}.pt')
            if not path.is_file():
                raise FileNotFoundError(path)
            state = torch.load(path, map_location='cpu', weights_only=True)
            model = TeacherGuidedQNN(teacher)
            model.load_state_dict(state, strict=True)
            loss, accuracy = evaluate(model, loader)
            rows.append(dict(seed=seed, method=method, val_samples=len(val), loss=loss, accuracy_percent=accuracy))
            states[method] = state
            print(f'seed={seed} {method:9s} full_val_accuracy={accuracy:.4f}% loss={loss:.6f}', flush=True)
        max_diff = max(float((states['plaintext'][key].float() - states['ckks'][key].float()).abs().max()) for key in states['plaintext'] if states['plaintext'][key].is_floating_point())
        print(f'seed={seed} max_state_difference={max_diff:.3e}', flush=True)
    with args.output.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['seed','method','val_samples','loss','accuracy_percent'])
        writer.writeheader()
        writer.writerows(rows)
    for method in ('plaintext', 'ckks'):
        values = np.array([r['accuracy_percent'] for r in rows if r['method'] == method])
        print(f'{method} full_validation_mean={values.mean():.4f}% sample_sd={values.std(ddof=1):.4f} percentage_points', flush=True)
    print(f'CSV saved: {args.output}', flush=True)


if __name__ == '__main__':
    main()

