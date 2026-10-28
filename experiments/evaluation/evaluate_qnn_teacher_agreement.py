#!/usr/bin/env python3
"""Compare saved Hybrid QNN predictions with a pretrained CNN teacher. No training."""
import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from compare_classical_qnn_multiseed import ClassicalCNN, datasets, seed_all
from federated_qnn_teacher_guided import TeacherGuidedQNN


def load_weights(path):
    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except TypeError:
        return torch.load(path, map_location='cpu')


@torch.inference_mode()
def get_predictions(model, loader):
    model.eval()
    probabilities, labels = [], []
    for images, targets in loader:
        logits = model(images)
        probabilities.append(F.softmax(logits, dim=1).cpu())
        labels.append(targets.reshape(-1).long().cpu())
    return torch.cat(probabilities), torch.cat(labels)


def compare(teacher_p, student_p, labels):
    t = teacher_p.argmax(dim=1)
    s = student_p.argmax(dim=1)
    correct_t = t.eq(labels)
    correct_s = s.eq(labels)
    agree = t.eq(s)
    eps = 1e-10
    p = teacher_p.clamp_min(eps)
    q = student_p.clamp_min(eps)
    midpoint = (p + q) / 2
    js = 0.5 * (p * (p.log() - midpoint.log())).sum(dim=1).mean()
    js += 0.5 * (q * (q.log() - midpoint.log())).sum(dim=1).mean()
    n = len(labels)
    both_correct = (correct_t & correct_s).sum().item()
    both_wrong = ((~correct_t) & (~correct_s)).sum().item()
    return {
        'examples': n,
        'teacher_accuracy_pct': 100 * correct_t.float().mean().item(),
        'student_accuracy_pct': 100 * correct_s.float().mean().item(),
        'prediction_agreement_pct': 100 * agree.float().mean().item(),
        'agreement_when_teacher_correct_pct': 100 * agree[correct_t].float().mean().item() if correct_t.any() else float('nan'),
        'both_correct_pct': 100 * both_correct / n,
        'both_wrong_same_class_pct': 100 * ((~correct_t) & (~correct_s) & agree).sum().item() / n,
        'teacher_only_correct_pct': 100 * (correct_t & (~correct_s)).sum().item() / n,
        'student_only_correct_pct': 100 * ((~correct_t) & correct_s).sum().item() / n,
        'js_divergence_nats': js.item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix', default='qnn_accuracy_comparison_10rounds')
    parser.add_argument('--source-prefix', default='experiment6_5k')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--data-seed', type=int, default=42)
    parser.add_argument('--train-size', type=int, default=1000)
    parser.add_argument('--val-size', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--split', choices=['val', 'test', 'both'], default='both')
    args = parser.parse_args()
    torch.set_num_threads(2)
    seed_all(args.seed)
    _, val_loader, test_loader, _ = datasets(args.data_seed, args.train_size, args.val_size, args.batch_size)
    teacher_path = Path(f'{args.source_prefix}_seed{args.seed}_source_final.pt')
    if not teacher_path.is_file():
        raise FileNotFoundError(teacher_path)
    teacher = ClassicalCNN()
    teacher.load_state_dict(load_weights(teacher_path))
    teacher.eval()

    checkpoints = [(setup, method, Path(f'{args.prefix}_{setup}_{method}.pt'))
                   for setup in ('single', 'five') for method in ('random', 'mapped')]
    for _, _, path in checkpoints:
        if not path.is_file():
            raise FileNotFoundError(path)

    loaders = {}
    if args.split in ('val', 'both'):
        loaders['val'] = val_loader
    if args.split in ('test', 'both'):
        loaders['test'] = test_loader

    rows = []
    for split, loader in loaders.items():
        teacher_p, labels = get_predictions(teacher, loader)
        print(f'{split}: {len(labels)} examples; teacher accuracy={100 * teacher_p.argmax(1).eq(labels).float().mean().item():.2f}%', flush=True)
        for setup, method, path in checkpoints:
            student = TeacherGuidedQNN(teacher)
            student.load_state_dict(load_weights(path))
            student_p, student_labels = get_predictions(student, loader)
            if not torch.equal(labels, student_labels):
                raise RuntimeError('Data order mismatch; cannot compare predictions')
            metrics = compare(teacher_p, student_p, labels)
            row = {'split': split, 'setup': setup, 'method': method, 'checkpoint': str(path), **metrics}
            rows.append(row)
            print(f'  {setup:6s} {method:7s} accuracy={metrics["student_accuracy_pct"]:6.2f}% '
                  f'agreement={metrics["prediction_agreement_pct"]:6.2f}% '
                  f'JS={metrics["js_divergence_nats"]:.5f}', flush=True)
    output = Path(f'{args.prefix}_teacher_agreement.csv')
    with output.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Saved: {output}', flush=True)


if __name__ == '__main__':
    main()

