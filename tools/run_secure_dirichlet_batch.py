#!/usr/bin/env python3
"""Parallel queue for the native-224 CKKS+ML-DSA Dirichlet run matrix.

Run from ~/medical_fl. Defaults to only 2 concurrent processes; increase to 4
only after live memory/CPU usage is checked and UiS policy allows it.

Safety: completed experiment pairs are skipped, incomplete results stop the queue,
all workers write separate logs, and no plaintext output directory is modified.
"""
import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ALPHAS = ('0.1', '0.5', '1', '10', '100')
SEEDS = (42, 43, 44, 45, 46)
SCRIPT = Path('experiments/high_resolution/hqnn224_secure_dirichlet_earlystop.py')
RESULTS = Path('results/high_resolution/native224_secure_dirichlet_fedavg')
CHECKPOINTS = Path('checkpoints/high_resolution/native224_secure_dirichlet_fedavg')
LOGS = Path('results/high_resolution/native224_secure_dirichlet_logs')
PLAIN = Path('results/high_resolution/native224_dirichlet_fedavg')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=2, choices=(1, 2, 3, 4),
                   help='Use 2 initially; 4 only after a successful two-worker test')
    p.add_argument('--seeds', nargs='+', type=int, default=SEEDS, choices=SEEDS)
    p.add_argument('--alphas', nargs='+', default=ALPHAS, choices=ALPHAS)
    p.add_argument('--max-rounds', type=int, default=300)
    p.add_argument('--min-rounds', type=int, default=50)
    p.add_argument('--patience', type=int, default=40)
    p.add_argument('--min-delta', type=float, default=0.001)
    p.add_argument('--torch-threads', type=int, default=2)
    p.add_argument('--data-root', default=None)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args(argv)
    if a.max_rounds < a.min_rounds or a.min_rounds < 1:
        p.error('max-rounds must be >= min-rounds >= 1')
    if a.patience < 1 or a.torch_threads < 1 or a.min_delta < 0:
        p.error('Invalid patience, threads or min-delta')
    return a


def is_complete(name):
    summary = RESULTS / name / 'summary.json'
    best = CHECKPOINTS / name / 'best_val_macro_f1.pt'
    history = RESULTS / name / 'history.csv'
    if not (summary.is_file() and best.is_file() and history.is_file()):
        return False
    try:
        payload = json.loads(summary.read_text())
        return (payload.get('completed_rounds', 0) > 0 and
                payload.get('checkpoint_selection') == 'best_validation_macro_f1' and
                payload.get('partition_reused_exactly') is True)
    except (OSError, ValueError):
        return False


def make_plan(a):
    if not SCRIPT.is_file():
        raise RuntimeError(f'Cannot find training script: {SCRIPT}')
    plan, skipped = [], []
    for seed in dict.fromkeys(a.seeds):
        for alpha in dict.fromkeys(a.alphas):
            name = f'alpha{alpha}_seed{seed}'
            if not (PLAIN / name / 'partition.json').is_file():
                raise RuntimeError(f'Original plaintext partition is missing: {name}')
            out = RESULTS / name
            ckpt = CHECKPOINTS / name
            if is_complete(name):
                skipped.append(name)
            elif out.exists() or ckpt.exists():
                raise RuntimeError(
                    f'Incomplete secure experiment: {name}; inspect it manually. '
                    'Do NOT overwrite existing directories.')
            else:
                plan.append((name, alpha, seed))
    return plan, skipped


def run_one(item, a, environment):
    name, alpha, seed = item
    log = LOGS / f'{name}.log'
    command = [
        sys.executable, '-u', str(SCRIPT),
        '--alpha', alpha, '--seed', str(seed),
        '--max-rounds', str(a.max_rounds),
        '--min-rounds', str(a.min_rounds),
        '--patience', str(a.patience), '--min-delta', str(a.min_delta),
        '--torch-threads', str(a.torch_threads),
    ]
    if a.data_root:
        command += ['--data-root', a.data_root]
    start = time.perf_counter()
    print(f'[START] {name} | logfile={log}', flush=True)
    with log.open('w') as fp:
        code = subprocess.call(command, stdout=fp, stderr=subprocess.STDOUT, env=environment)
    seconds = time.perf_counter() - start
    if code != 0:
        print(f'[FAILED] {name} | exit={code} | elapsed={seconds:.1f}s | {log}', flush=True)
        return False, name
    if not is_complete(name):
        print(f'[FAILED] {name} | successful exit but missing completed outputs | {log}', flush=True)
        return False, name
    print(f'[DONE] {name} | elapsed={seconds:.1f}s', flush=True)
    return True, name


def main(argv=None):
    a = parse_args(argv)
    if not Path('config.py').is_file():
        raise SystemExit('Run from ~/medical_fl project root (config.py not found).')
    plan, skipped = make_plan(a)
    print(f'[PLAN] queued={len(plan)} skipped_complete={len(skipped)} '
          f'workers={a.workers} | threads/worker={a.torch_threads}', flush=True)
    for name in skipped:
        print(f'[SKIP] {name}', flush=True)
    for name, alpha, seed in plan:
        print(f'[QUEUE] {name}', flush=True)
    if a.dry_run:
        print('[DRY RUN] No training started and no files created.', flush=True)
        return
    if not plan:
        print('[COMPLETE] All selected experiments already finished.', flush=True)
        return
    LOGS.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env['PYTHONPATH'] = f'{Path.cwd()}{os.pathsep}{env.get("PYTHONPATH", "")}'
    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        env[k] = str(a.torch_threads)
    env['PYTHONUNBUFFERED'] = '1'
    successes, failures = [], []
    # Dispatch at most max_workers in parallel; fail loudly on any task failure.
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as executor:
        futures = {executor.submit(run_one, item, a, env): item[0] for item in plan}
        for future in concurrent.futures.as_completed(futures):
            ok, name = future.result()
            (successes if ok else failures).append(name)
    print(f'[BATCH SUMMARY] successful={len(successes)} failed={len(failures)} '
          f'skipped_existing={len(skipped)}', flush=True)
    if failures:
        print('[FAILED EXPERIMENTS] ' + ', '.join(failures), flush=True)
        raise SystemExit(1)
    print('[COMPLETE] All requested secure experiments verified.', flush=True)


if __name__ == '__main__':
    main()
