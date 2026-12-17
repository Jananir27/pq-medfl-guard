#!/usr/bin/env python3
"""One-shot official PathMNIST-224 independent test evaluation of 25 trained SECURE HQNN Dirichlet FedAvg checkpoints.

Run from medical_fl:
  PYTHONPATH="$PWD" python -u experiments/high_resolution/eval_native224_secure_dirichlet_test.py --check-only
  nohup env PYTHONPATH="$PWD" python -u experiments/high_resolution/eval_native224_secure_dirichlet_test.py \
      > results/high_resolution/native224_secure_dirichlet_test_run.log 2>&1 < /dev/null &

No training and no model selection on test data. Best checkpoints were selected on validation macro-F1.
All 25 evaluations run sequentially, loading the official test set only once, and can be resumed safely.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ALPHAS = (0.1, 0.5, 1.0, 10.0, 100.0)
SEEDS = (42, 43, 44, 45, 46)
N_CLASSES = 9
EXPECTED_TEST_IMAGES = 7180
RESULT_FIELDS = (
    'alpha', 'seed', 'test_samples', 'test_accuracy', 'test_macro_f1',
    'test_loss', 'best_val_macro_f1', 'generalization_gap_f1',
    'best_round', 'training_completed_rounds', 'stopped_early',
    'test_wall_seconds', 'checkpoint',
)


def alpha_name(alpha: float) -> str:
    return str(int(alpha)) if float(alpha).is_integer() else str(alpha)


def write_csv(path: Path, rows, fields) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})
    temporary.replace(path)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def checkpoint_for(root: Path, alpha: float, seed: int) -> Path:
    return (root / 'checkpoints/high_resolution/native224_secure_dirichlet_fedavg'
            / f'alpha{alpha_name(alpha)}_seed{seed}' / 'best_val_macro_f1.pt')


def training_summary_for(root: Path, alpha: float, seed: int) -> Path:
    return (root / 'results/high_resolution/native224_secure_dirichlet_fedavg'
            / f'alpha{alpha_name(alpha)}_seed{seed}' / 'summary.json')


def read_checkpoint_and_summary(root: Path, alpha: float, seed: int):
    path = checkpoint_for(root, alpha, seed)
    summary_path = training_summary_for(root, alpha, seed)
    if not path.is_file():
        raise FileNotFoundError(f'Missing selected checkpoint: {path}')
    if not summary_path.is_file():
        raise FileNotFoundError(f'Missing completed training summary: {summary_path}')
    summary = json.loads(summary_path.read_text())
    if int(summary['seed']) != seed or float(summary['alpha']) != alpha:
        raise RuntimeError(f'Training summary metadata mismatch: {summary_path}')
    if summary.get('architecture') != 'HQNN224NativePooled':
        raise RuntimeError(f'Unexpected architecture in: {summary_path}')
    if summary.get('checkpoint_selection') != 'best_validation_macro_f1':
        raise RuntimeError(f'Checkpoint not selected on validation macro-F1: {summary_path}')
    if not (summary.get('all_omission_checks_rejected') is True and
            int(summary.get('prediction_disagreements_total', -1)) == 0 and
            summary.get('partition_reused_exactly') is True):
        raise RuntimeError(f'Security validation record incomplete or failed: {summary_path}')
    if list(summary.get('image_size', [])) != [224, 224]:
        raise RuntimeError(f'Unexpected training image size: {summary_path}')
    try:
        ckpt = torch.load(path, map_location='cpu', weights_only=True)
    except Exception as exc:
        raise RuntimeError(f'Cannot safely load checkpoint {path}: {exc}') from exc
    if not isinstance(ckpt, dict) or not isinstance(ckpt.get('model_state'), dict):
        raise RuntimeError(f'Checkpoint missing model_state: {path}')
    if int(ckpt['seed']) != seed or float(ckpt['alpha']) != alpha:
        raise RuntimeError(f'Checkpoint seed/alpha mismatch: {path}')
    if ckpt.get('architecture') != 'HQNN224NativePooled':
        raise RuntimeError(f'Checkpoint architecture mismatch: {path}')
    if int(ckpt['round']) != int(summary['best_round']):
        raise RuntimeError(f'Best model round mismatch: {path}')
    if not math.isclose(float(ckpt['val_macro_f1']), float(summary['best_val_macro_f1']),
                        rel_tol=0, abs_tol=1e-10):
        raise RuntimeError(f'Best validation F1 mismatch: {path}')
    return path, ckpt, summary


def completed_test_result(out_dir: Path, alpha: float, seed: int):
    result_path = out_dir / 'result.json'
    other = ['confusion_matrix.csv', 'per_class.csv', 'predictions.csv']
    if not result_path.is_file():
        return None
    if any(not (out_dir / x).is_file() for x in other):
        raise RuntimeError(f'Incomplete existing test output: {out_dir} (missing CSV); '
                           'inspect before rerunning. Do not overwrite blindly.')
    row = json.loads(result_path.read_text())
    if float(row['alpha']) != alpha or int(row['seed']) != seed:
        raise RuntimeError(f'Existing test result metadata mismatch: {result_path}')
    if int(row['test_samples']) != EXPECTED_TEST_IMAGES:
        raise RuntimeError(f'Unexpected test count in: {result_path}')
    return row


def rebuild_summaries(output_root: Path):
    rows = []
    for alpha in ALPHAS:
        for seed in SEEDS:
            out_dir = output_root / f'alpha{alpha_name(alpha)}_seed{seed}'
            existing = completed_test_result(out_dir, alpha, seed)
            if existing is not None:
                rows.append(existing)
    if not rows:
        return
    write_csv(output_root / 'test_results.csv', rows, RESULT_FIELDS)
    by_alpha = []
    for alpha in ALPHAS:
        group = [row for row in rows if float(row['alpha']) == alpha]
        if not group:
            continue
        item = {'alpha': alpha, 'n_seeds': len(group)}
        for metric in ('test_macro_f1', 'test_accuracy', 'test_loss',
                       'best_val_macro_f1', 'generalization_gap_f1', 'best_round'):
            x = np.asarray([float(row[metric]) for row in group], dtype=float)
            item['mean_' + metric] = float(x.mean())
            item['std_' + metric] = float(x.std(ddof=1)) if len(x) > 1 else None
        by_alpha.append(item)
    fields = ['alpha', 'n_seeds']
    for metric in ('test_macro_f1', 'test_accuracy', 'test_loss',
                   'best_val_macro_f1', 'generalization_gap_f1', 'best_round'):
        fields.extend(['mean_' + metric, 'std_' + metric])
    write_csv(output_root / 'alpha_summary.csv', by_alpha, fields)
    print(f'[AGGREGATE] Saved {len(rows)}/25 test results -> {output_root / "test_results.csv"}', flush=True)
    for row in by_alpha:
        mean = row['mean_test_macro_f1']
        sd = row['std_test_macro_f1']
        sd_string = f'{sd:.4f}' if sd is not None else 'pending'
        print(f'    alpha={row["alpha"]:g} n={row["n_seeds"]}/5 '
              f'test macro-F1={mean:.4f} +/- {sd_string} (sample SD)', flush=True)


def evaluate_one(model, test_loader, progress_every: int):
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                                 precision_recall_fscore_support)

    model.eval()
    true, pred = [], []
    loss_sum = 0.0
    started = time.perf_counter()
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader, start=1):
            labels = labels.reshape(-1).long()
            logits = model(images)
            if logits.ndim != 2 or logits.shape[1] != N_CLASSES:
                raise RuntimeError(f'Unexpected model output shape {tuple(logits.shape)}')
            loss_sum += torch.nn.functional.cross_entropy(
                logits, labels, reduction='sum').item()
            true.extend(labels.tolist())
            pred.extend(logits.argmax(dim=1).tolist())
            if progress_every > 0 and batch_idx % progress_every == 0:
                print(f'    evaluated {len(true):,}/{EXPECTED_TEST_IMAGES:,} test images', flush=True)
    if len(true) != EXPECTED_TEST_IMAGES:
        raise RuntimeError(f'Expected {EXPECTED_TEST_IMAGES} test predictions, got {len(true)}')
    true_arr = np.asarray(true, dtype=int)
    pred_arr = np.asarray(pred, dtype=int)
    cm = confusion_matrix(true_arr, pred_arr, labels=list(range(N_CLASSES)))
    pr, recall, per_class_f1, support = precision_recall_fscore_support(
        true_arr, pred_arr, labels=list(range(N_CLASSES)), zero_division=0)
    per_class = [dict(class_id=c, support=int(support[c]),
                      precision=float(pr[c]), recall=float(recall[c]),
                      f1=float(per_class_f1[c])) for c in range(N_CLASSES)]
    metrics = {
        'test_samples': len(true),
        'test_accuracy': float(accuracy_score(true_arr, pred_arr)),
        'test_macro_f1': float(f1_score(true_arr, pred_arr,
                                          labels=list(range(N_CLASSES)),
                                          average='macro', zero_division=0)),
        'test_loss': float(loss_sum / len(true)),
        'test_wall_seconds': float(time.perf_counter() - started),
    }
    return metrics, true, pred, cm, per_class


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--alpha', type=float, choices=ALPHAS,
                        help='Evaluate one Dirichlet alpha (default: all five)')
    parser.add_argument('--seed', type=int, choices=SEEDS,
                        help='Evaluate one model seed (default: all five)')
    parser.add_argument('--check-only', action='store_true',
                        help='Validate checkpoint/summary metadata; do not load PathMNIST or evaluate')
    parser.add_argument('--data-root', type=Path, default=None,
                        help='Location of existing MedMNIST .npz datasets; default: MedMNIST standard location')
    parser.add_argument('--download', action='store_true',
                        help='Allow MedMNIST to download missing official test data')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--progress-every', type=int, default=100,
                        help='Print progress every N test batches (0 disables)')
    args = parser.parse_args()
    if args.batch_size < 1 or args.progress_every < 0:
        parser.error('batch-size must be >=1 and progress-every >=0')
    root = args.project_root.expanduser().resolve()
    if not (root / 'experiments/high_resolution/hqnn224_native_pooled.py').is_file():
        raise FileNotFoundError(f'Could not locate HQNN model source under {root}')
    sys.path.insert(0, str(root))
    selected = [(a, s) for a in ALPHAS if args.alpha is None or a == args.alpha
                for s in SEEDS if args.seed is None or s == args.seed]
    out_root = root / 'results/high_resolution/native224_secure_dirichlet_test'

    print('Official SECURE HQNN independent PathMNIST test evaluation, 224x224', flush=True)
    print(f'Project: {root}\nModels selected: {len(selected)}', flush=True)
    print('Test set is used for evaluation only, never training or checkpoint selection.', flush=True)

    # Check all required inputs first, before loading the data or writing results.
    for alpha, seed in selected:
        path, ckpt, summary = read_checkpoint_and_summary(root, alpha, seed)
        output = out_root / f'alpha{alpha_name(alpha)}_seed{seed}'
        already_done = completed_test_result(output, alpha, seed)
        print(f'[CHECK] alpha={alpha:g} seed={seed} best round={ckpt["round"]} '
              f'val F1={ckpt["val_macro_f1"]:.4f} '
              f'test={"DONE" if already_done else "PENDING"} '
              f'checkpoint={path.relative_to(root)}', flush=True)
        del ckpt
    if args.check_only:
        print('CHECK COMPLETE. No dataset loaded; no test evaluations performed.', flush=True)
        return

    pending = [(a, s) for a, s in selected if completed_test_result(
        out_root / f'alpha{alpha_name(a)}_seed{s}', a, s) is None]
    if not pending:
        print('All selected test results already exist. Regenerating aggregate CSVs.', flush=True)
        rebuild_summaries(out_root)
        return

    from torch.utils.data import DataLoader
    from torchvision import transforms
    import medmnist
    from medmnist import INFO
    from experiments.high_resolution.hqnn224_native_pooled import HQNN224NativePooled

    torch.set_num_threads(4)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    cls = getattr(medmnist, INFO['pathmnist']['python_class'])
    data_kwargs = dict(split='test', size=224, transform=transform,
                       mmap_mode='r', download=args.download)
    if args.data_root is not None:
        data_kwargs['root'] = str(args.data_root.expanduser())
    print('[DATA] Loading official PathMNIST 224x224 TEST split once...', flush=True)
    try:
        test_dataset = cls(**data_kwargs)
    except Exception as exc:
        raise RuntimeError(
            'Could not load official PathMNIST-224 test dataset. '
            'If it is not present locally, rerun with --download. '
            f'Original error: {exc}') from exc
    if len(test_dataset) != EXPECTED_TEST_IMAGES:
        raise RuntimeError(f'Expected {EXPECTED_TEST_IMAGES} official test images, '
                           f'found {len(test_dataset)}')
    if tuple(test_dataset.imgs.shape[1:3]) != (224, 224):
        raise RuntimeError(f'Unexpected test resolution: {test_dataset.imgs.shape}')
    loader = DataLoader(test_dataset, batch_size=args.batch_size,
                        shuffle=False, num_workers=0)
    print(f'[DATA] {len(test_dataset):,} official TEST images, native 224x224, '
          f'batch size={args.batch_size}', flush=True)

    for num, (alpha, seed) in enumerate(pending, start=1):
        output = out_root / f'alpha{alpha_name(alpha)}_seed{seed}'
        ckpt_path, ckpt, train_summary = read_checkpoint_and_summary(root, alpha, seed)
        print(f'\n[START {num}/{len(pending)}] alpha={alpha:g} seed={seed} '
              f'best_round={ckpt["round"]} validation_macro_F1={ckpt["val_macro_f1"]:.4f}', flush=True)
        model = HQNN224NativePooled()
        model.load_state_dict(ckpt['model_state'], strict=True)
        metrics, actual, predicted, cm, per_class = evaluate_one(
            model, loader, args.progress_every)
        result = {
            'alpha': alpha,
            'seed': seed,
            **metrics,
            'best_val_macro_f1': float(ckpt['val_macro_f1']),
            'generalization_gap_f1': float(ckpt['val_macro_f1']) - metrics['test_macro_f1'],
            'best_round': int(ckpt['round']),
            'training_completed_rounds': int(train_summary['completed_rounds']),
            'stopped_early': bool(train_summary['stopped_early']),
            'checkpoint': str(ckpt_path.relative_to(root)),
            'selection': 'best validation macro-F1; official test never used for selection',
            'test_split': 'official PathMNIST test',
            'test_image_size': [224, 224],
            'architecture': 'HQNN224NativePooled',
            'method': 'secure_ckks_mldsa',
            'secure_aggregation': 'CKKS',
            'signature_scheme': 'ML-DSA',
        }
        output.mkdir(parents=True, exist_ok=True)
        write_csv(output / 'predictions.csv',
                  ({'test_index': i, 'true_label': t, 'predicted_label': p}
                   for i, (t, p) in enumerate(zip(actual, predicted))),
                  ('test_index', 'true_label', 'predicted_label'))
        write_csv(output / 'per_class.csv', per_class,
                  ('class_id', 'support', 'precision', 'recall', 'f1'))
        write_csv(output / 'confusion_matrix.csv',
                  (dict(true_class=i, **{f'pred_{j}': int(cm[i, j])
                                         for j in range(N_CLASSES)})
                   for i in range(N_CLASSES)),
                  ('true_class', *[f'pred_{j}' for j in range(N_CLASSES)]))
        # Final sentinel; only written when the three CSV outputs are complete.
        write_json(output / 'result.json', result)
        print(f'[DONE] alpha={alpha:g} seed={seed} '
              f'test accuracy={metrics["test_accuracy"]:.4f} '
              f'macro-F1={metrics["test_macro_f1"]:.4f} '
              f'loss={metrics["test_loss"]:.4f} '
              f'time={metrics["test_wall_seconds"]:.1f}s', flush=True)
        rebuild_summaries(out_root)
        del model, ckpt

    print('\n[COMPLETE] All selected independent test evaluations processed.', flush=True)
    print(f'Results: {out_root}', flush=True)
    print('Do not choose or retrain checkpoints using the test results.', flush=True)


if __name__ == '__main__':
    main()
