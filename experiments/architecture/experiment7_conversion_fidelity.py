#!/usr/bin/env python3
"""Experiment 7: pre-fine-tuning classical/QNN fidelity; validation only."""
import argparse, copy, csv, math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from compare_classical_qnn_multiseed import ClassicalCNN, datasets, seed_all
from model_qnn import HybridQNN

@torch.no_grad()
def representation_mean(source, subset, batch_size):
    source.eval()
    total = torch.zeros(4)
    count = 0
    for x, _ in DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0):
        z = torch.tanh(source.pre_quantum(source.features(x).flatten(1))) * torch.pi
        total += z.sum(0).cpu()
        count += len(x)
    return total / count

@torch.no_grad()
def compare(teacher, student, loader):
    teacher.eval(); student.eval()
    n = tc = sc = agree = 0
    js_sum = mae_sum = kl_sum = 0.
    eps = 1e-12
    for x, y in loader:
        t = teacher(x); s = student(x)
        # MedMNIST labels may be [batch, 1]. Comparing against [batch]
        # without flattening broadcasts to [batch, batch] and inflates accuracy.
        y = y.reshape(-1).long()
        if t.ndim != 2 or s.ndim != 2 or t.shape[0] != y.numel():
            raise ValueError(f'Unexpected shapes: teacher={t.shape}, student={s.shape}, labels={y.shape}')
        if t.shape != s.shape:
            raise ValueError(f'Output shapes differ: {t.shape}, {s.shape}')
        p = t.softmax(1); q = s.softmax(1); m = (p + q) / 2
        tc += (t.argmax(1) == y).sum().item()
        sc += (s.argmax(1) == y).sum().item()
        agree += (t.argmax(1) == s.argmax(1)).sum().item()
        kl_sum += (p * ((p + eps).log() - (q + eps).log())).sum().item()
        js_sum += (0.5 * ((p * ((p + eps).log() - (m + eps).log())).sum(1) +
                          (q * ((q + eps).log() - (m + eps).log())).sum(1))).sum().item()
        mae_sum += (p - q).abs().mean(1).sum().item()
        n += y.numel()
    return dict(n=n, teacher_acc=tc/n, qnn_acc=sc/n, agreement=agree/n,
                kl=kl_sum/n, js=js_sum/n, probability_mae=mae_sum/n)

def save_csv(path, rows):
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[42,43,44,45,46])
    ap.add_argument('--data-seed', type=int, default=42)
    ap.add_argument('--train-size', type=int, default=5000)
    ap.add_argument('--val-size', type=int, default=200)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--source-prefix', default='experiment6_5k')
    ap.add_argument('--prefix', default='experiment7_fidelity')
    args = ap.parse_args()
    torch.set_num_threads(1)
    train, val, _, _ = datasets(args.data_seed, args.train_size, args.val_size, args.batch_size)
    rows = []
    for seed in args.seeds:
        path = Path(f'{args.source_prefix}_seed{seed}_source_final.pt')
        if not path.is_file():
            raise FileNotFoundError(f'Missing {path}. Experiment 6 must have saved source checkpoints.')
        seed_all(seed)
        teacher = ClassicalCNN()
        teacher.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        mu = representation_mean(teacher, train, args.batch_size)
        w = teacher.hidden.weight.detach().cpu()
        b = teacher.hidden.bias.detach().cpu()
        if w.shape != (24,4) or b.shape != (24,):
            raise ValueError(f'Unexpected hidden shapes {w.shape}, {b.shape}')
        bias_angles = math.pi * torch.tanh(b)
        weight_angles = math.pi * torch.tanh(w @ mu + b)
        perm = torch.randperm(24, generator=torch.Generator().manual_seed(seed + 30000))
        seed_all(seed + 10000)
        base = HybridQNN()
        base.features.load_state_dict(teacher.features.state_dict())
        base.pre_quantum.load_state_dict(teacher.pre_quantum.state_dict())
        methods = {'random': None, 'bias_mapped': bias_angles,
                   'weight_mapped': weight_angles, 'weight_shuffled': weight_angles[perm]}
        print(f'\nSEED {seed} — BEFORE fine-tuning', flush=True)
        for method, angles in methods.items():
            student = copy.deepcopy(base)
            if angles is not None:
                with torch.no_grad():
                    student.quantum.weights.copy_(angles.reshape_as(student.quantum.weights))
            result = compare(teacher, student, val)
            rows.append(dict(seed=seed, method=method, **result))
            print(f"  {method:16s} teacher={result['teacher_acc']:.2%} "
                  f"QNN={result['qnn_acc']:.2%} agreement={result['agreement']:.2%} "
                  f"JS={result['js']:.5f}", flush=True)
        save_csv(f'{args.prefix}_per_seed.csv', rows)
    aggregate = []
    print('\nAGGREGATE (mean ± sample SD)', flush=True)
    for method in ('random', 'bias_mapped', 'weight_mapped', 'weight_shuffled'):
        group = [r for r in rows if r['method'] == method]
        record = {'method': method}
        for metric in ('qnn_acc', 'agreement', 'kl', 'js', 'probability_mae'):
            a = np.array([r[metric] for r in group])
            record[f'{metric}_mean'] = float(a.mean())
            record[f'{metric}_sd'] = float(a.std(ddof=1)) if len(a)>1 else float('nan')
        aggregate.append(record)
        print(f"  {method:16s} agreement={record['agreement_mean']:.2%} "
              f"± {record['agreement_sd']:.2%}, JS={record['js_mean']:.5f}", flush=True)
    save_csv(f'{args.prefix}_aggregate.csv', aggregate)
    print('Validation only. Random classifier heads limit interpretation of fidelity.', flush=True)

if __name__ == '__main__':
    main()

