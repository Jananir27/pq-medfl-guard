#!/usr/bin/env python3
"""Analyze Experiment 3 history CSVs without retraining or altering inputs."""
import argparse
import csv
import math
from pathlib import Path
from collections import defaultdict
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODELS = ['classical_reference', 'classical_matched', 'hybrid_random', 'hybrid_mapped_1p0']
LABELS = {'classical_reference':'Original classical CNN', 'classical_matched':'Matched classical CNN', 'hybrid_random':'Random hybrid QNN', 'hybrid_mapped_1p0':'Mapped hybrid QNN'}

def number(x):
    try: return float(x)
    except (ValueError, TypeError): return float('nan')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',nargs='+',type=int,default=[42,43,44,45,46])
    ap.add_argument('--prefix',default='experiment4')
    ap.add_argument('--input-dir',type=Path,default=Path('results/architecture'))
    args=ap.parse_args()
    by_model=defaultdict(dict)
    for seed in args.seeds:
        path=args.input_dir / f'experiment3_seed{seed}_corrected_history.csv'
        if not path.exists(): ap.error(f'Missing input: {path}')
        with path.open(newline='') as f:
            reader=csv.DictReader(f)
            required={'seed','model','epoch','train_loss','train_accuracy','val_loss','val_accuracy','quantum_gradient_norm','cumulative_train_seconds'}
            if not required.issubset(reader.fieldnames or []): ap.error(f'Missing columns in {path}')
            for row in reader:
                model=row['model']
                if model not in MODELS: continue
                if int(row['seed']) != seed: ap.error(f'Unexpected seed in {path}')
                by_model[model].setdefault(seed,[]).append({k:number(row[k]) for k in required if k not in ('seed','model')})
    for model in MODELS:
        for seed in args.seeds:
            rows=sorted(by_model[model].get(seed,[]),key=lambda r:r['epoch'])
            if not rows: ap.error(f'Missing model {model}, seed {seed}')
            if len(rows)!=len(set(r['epoch'] for r in rows)): ap.error(f'Duplicate epochs for {model}, seed {seed}')
            by_model[model][seed]=rows
    def plot_metric(metric, filename, ylabel, only_qnn=False, percent=False):
        fig,ax=plt.subplots(figsize=(10,6))
        models=MODELS[2:] if only_qnn else MODELS
        for model in models:
            epoch_map=defaultdict(list)
            for seed in args.seeds:
                for row in by_model[model][seed]:
                    val=row[metric]
                    if math.isfinite(val): epoch_map[int(row['epoch'])].append(val*(100 if percent else 1))
            epochs=sorted(epoch_map)
            means=[statistics.mean(epoch_map[e]) for e in epochs]
            sds=[statistics.stdev(epoch_map[e]) if len(epoch_map[e])>1 else 0 for e in epochs]
            line,=ax.plot(epochs,means,label=LABELS[model],linewidth=2)
            ax.fill_between(epochs,[m-s for m,s in zip(means,sds)],[m+s for m,s in zip(means,sds)],alpha=.14,color=line.get_color())
        ax.set(xlabel='Epoch',ylabel=ylabel)
        ax.grid(alpha=.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(filename,dpi=170)
        plt.close(fig)
    plot_metric('val_accuracy',f'{args.prefix}_validation_accuracy.png','Validation accuracy (%)',percent=True)
    plot_metric('train_loss',f'{args.prefix}_training_loss.png','Training loss')
    plot_metric('quantum_gradient_norm',f'{args.prefix}_quantum_gradients.png','Quantum gradient norm',only_qnn=True)
    summary=[]
    for model in MODELS:
        for seed in args.seeds:
            rows=by_model[model][seed]
            best=max(rows,key=lambda r:(r['val_accuracy'],-r['val_loss']))
            def first_at(threshold):
                return next((int(r['epoch']) for r in rows if r['val_accuracy']>=threshold), '')
            grads=[r['quantum_gradient_norm'] for r in rows if math.isfinite(r['quantum_gradient_norm'])]
            summary.append(dict(seed=seed,model=model,best_val_accuracy=best['val_accuracy'],best_epoch=int(best['epoch']),final_val_accuracy=rows[-1]['val_accuracy'],first_epoch_val_40pct=first_at(.40),first_epoch_val_50pct=first_at(.50),first_epoch_val_60pct=first_at(.60),final_cumulative_train_seconds=rows[-1]['cumulative_train_seconds'],mean_quantum_gradient_norm=statistics.mean(grads) if grads else '',min_quantum_gradient_norm=min(grads) if grads else '',max_quantum_gradient_norm=max(grads) if grads else '',finite_quantum_gradient_epochs=len(grads)))
    output=Path(f'{args.prefix}_per_seed_summary.csv')
    with output.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]))
        writer.writeheader(); writer.writerows(summary)
    print('EXPERIMENT 4 — FIVE-SEED CONVERGENCE SUMMARY')
    print('Note: threshold epoch is first observed crossing, not sustained convergence.')
    print('Gradient norm reflects the value recorded by the training script, not all network gradients.')
    for model in MODELS:
        subset=[r for r in summary if r['model']==model]
        acc=[r['best_val_accuracy']*100 for r in subset]
        times=[r['final_cumulative_train_seconds'] for r in subset]
        e50=[r['first_epoch_val_50pct'] for r in subset if r['first_epoch_val_50pct']!='']
        print(f'{LABELS[model]}: best val={statistics.mean(acc):.2f}% +/- {statistics.stdev(acc):.2f} pp; time={statistics.mean(times):.1f}s; reached 50%: {len(e50)}/{len(subset)} seeds'+(f', mean first epoch={statistics.mean(e50):.1f}' if e50 else ''))
        if model.startswith('hybrid'):
            print('  mean gradient norm across seeds: '+f'{statistics.mean(float(r["mean_quantum_gradient_norm"]) for r in subset):.5f}')
    random={r['seed']:r for r in summary if r['model']=='hybrid_random'}
    mapped={r['seed']:r for r in summary if r['model']=='hybrid_mapped_1p0'}
    diffs=[(mapped[s]['best_val_accuracy']-random[s]['best_val_accuracy'])*100 for s in args.seeds]
    print('Mapped minus random best validation (percentage points), by seed:', ', '.join(f'{s}: {d:+.1f}' for s,d in zip(args.seeds,diffs)))
    print('Mean paired difference:',f'{statistics.mean(diffs):+.2f} pp')
    print('Saved:',output, f'{args.prefix}_validation_accuracy.png', f'{args.prefix}_training_loss.png', f'{args.prefix}_quantum_gradients.png')

if __name__=='__main__': main()

