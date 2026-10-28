#!/usr/bin/env python3
"""Evaluate saved teacher and four Hybrid QNN checkpoints without retraining."""
import argparse
import csv
from pathlib import Path
import torch
from compare_classical_qnn_multiseed import ClassicalCNN, datasets, seed_all
from federated_qnn_teacher_guided import TeacherGuidedQNN, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix', default='qnn_accuracy_comparison_10rounds')
    parser.add_argument('--source-prefix', default='experiment6_5k')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--data-seed', type=int, default=42)
    parser.add_argument('--train-size', type=int, default=1000)
    parser.add_argument('--val-size', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(2)
    seed_all(args.seed)
    _, val_loader, test_loader, n_test = datasets(args.data_seed, args.train_size, args.val_size, args.batch_size)
    teacher_path = Path('experiment6_5k_seed42_source_final.pt')
    teacher = ClassicalCNN()
    teacher.load_state_dict(torch.load(teacher_path, map_location='cpu', weights_only=True))
    teacher.eval()
    results = []

    def record(setup, method, model, checkpoint):
        val_loss, val_acc = evaluate(model, val_loader)
        test_loss, test_acc = evaluate(model, test_loader)
        results.append(dict(setup=setup, method=method, checkpoint=str(checkpoint),
                            val_loss=val_loss, val_accuracy=val_acc,
                            test_loss=test_loss, test_accuracy=test_acc))
        print(f'{setup:7s} {method:9s} val={val_acc:6.2f}% test={test_acc:6.2f}%', flush=True)

    print(f'Evaluating {n_test} official PathMNIST test examples; no training', flush=True)
    record('teacher', 'classical', teacher, teacher_path)
    for setup in ('single', 'five'):
        for method in ('random', 'mapped'):
            path = Path(f'{args.prefix}_{setup}_{method}.pt')
            if not path.is_file():
                raise FileNotFoundError(f'Missing checkpoint: {path}')
            model = TeacherGuidedQNN(teacher)
            model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            model.eval()
            record(setup, method, model, path)
    output = Path(f'{args.prefix}_test_results.csv')
    with output.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f'Saved: {output}', flush=True)


if __name__ == '__main__':
    main()

