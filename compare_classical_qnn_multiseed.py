
#!/usr/bin/env python3
"""Five-seed PathMNIST classical CNN / random QNN / mapped QNN comparison.
Run from ~/medical_fl alongside model_qnn.py and config.py.
"""
import argparse
import copy
import csv
import random
import time
from pathlib import Path

import medmnist
import numpy as np
import torch
from medmnist import INFO
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from model_qnn import HybridQNN
from config import DATA_FLAG, NUM_CLASSES


class ClassicalCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.pre_quantum = nn.Linear(16 * 7 * 7, 4)
        self.hidden = nn.Linear(4, 24)
        self.classifier = nn.Linear(24, NUM_CLASSES)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = torch.tanh(self.pre_quantum(x)) * torch.pi
        x = torch.tanh(self.hidden(x))
        return self.classifier(x)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def datasets(data_seed, train_size, val_size, batch_size):
    info = INFO[DATA_FLAG]
    cls = getattr(medmnist, info["python_class"])
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3)])
    train = cls(split="train", transform=tfm, download=True)
    val = cls(split="val", transform=tfm, download=True)
    test = cls(split="test", transform=tfm, download=True)
    if train_size > len(train) or val_size > len(val):
        raise ValueError("Requested subset larger than official split")
    train_idx = np.random.default_rng(data_seed).permutation(len(train))[:train_size]
    val_idx = np.random.default_rng(data_seed + 1).permutation(len(val))[:val_size]
    train_subset = Subset(train, train_idx.tolist())
    val_loader = DataLoader(Subset(val, val_idx.tolist()), batch_size=batch_size,
                            shuffle=False, num_workers=0)
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_subset, val_loader, test_loader, len(test)


def train_epoch(model, loader, opt):
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    n = hits = 0
    loss_sum = grad_sum = 0.
    grad_n = 0
    for x, y in loader:
        y = y.view(-1).long()
        opt.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        if isinstance(model, HybridQNN):
            grad = model.quantum.weights.grad
            if grad is not None:
                grad_sum += grad.detach().norm().item()
                grad_n += 1
        opt.step()
        b = len(y)
        n += b
        hits += (logits.argmax(1) == y).sum().item()
        loss_sum += loss.item() * b
    return loss_sum / n, hits / n, (grad_sum / grad_n if grad_n else float("nan"))


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    n = hits = 0
    loss_sum = 0.
    for x, y in loader:
        y = y.view(-1).long()
        logits = model(x)
        b = len(y)
        n += b
        hits += (logits.argmax(1) == y).sum().item()
        loss_sum += loss_fn(logits, y).item() * b
    return loss_sum / n, hits / n


def train_one(model_name, model, seed, train_subset, val_loader, test_loader,
              args, history_writer, summary_writer):
    model.to("cpu")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    best_acc, best_loss, best_epoch = -1., float("inf"), 0
    best_state = None
    train_seconds = 0.
    print(f"\nSeed {seed} | {model_name} | {count} parameters", flush=True)
    for epoch in range(1, args.epochs + 1):
        # Identical per-epoch sample order across models for this seed.
        g = torch.Generator().manual_seed(seed * 10000 + epoch)
        loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True,
                            generator=g, num_workers=0)
        t0 = time.perf_counter()
        train_loss, train_acc, grad = train_epoch(model, loader, opt)
        elapsed = time.perf_counter() - t0
        train_seconds += elapsed
        val_loss, val_acc = evaluate(model, val_loader)
        history_writer.writerow({
            "seed": seed, "model": model_name, "epoch": epoch, "parameters": count,
            "train_loss": train_loss, "train_accuracy": train_acc,
            "val_loss": val_loss, "val_accuracy": val_acc,
            "epoch_train_seconds": elapsed, "cumulative_train_seconds": train_seconds,
            "quantum_gradient_norm": grad})
        if val_acc > best_acc or (val_acc == best_acc and val_loss < best_loss):
            best_acc, best_loss, best_epoch = val_acc, val_loss, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % args.print_every == 0 or epoch == args.epochs:
            print(f"  epoch {epoch:>2}/{args.epochs}: val={val_acc:.2%} "
                  f"best={best_acc:.2%} train={train_acc:.2%} "
                  f"q_grad={grad:.4g}", flush=True)
    model.load_state_dict(best_state)
    # Test only after choosing the checkpoint using validation data.
    test_loss, test_acc = evaluate(model, test_loader)
    ckpt = f"{args.prefix}_seed{seed}_{model_name}_best.pt"
    torch.save(best_state, ckpt)
    summary_writer.writerow({
        "seed": seed, "model": model_name, "parameters": count,
        "best_epoch": best_epoch, "best_val_accuracy": best_acc,
        "best_val_loss": best_loss, "test_accuracy": test_acc,
        "test_loss": test_loss, "train_seconds": train_seconds,
        "checkpoint": ckpt})
    print(f"  BEST epoch={best_epoch}, val={best_acc:.2%}, "
          f"test={test_acc:.2%}, train_time={train_seconds:.1f}s", flush=True)
    return model


def aggregate_and_plot(prefix, summary_path, history_path, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(summary_path, newline="")))
    names = ("classical_cnn", "hybrid_random", "hybrid_mapped")
    agg_path = f"{prefix}_aggregate.csv"
    with open(agg_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "model", "n_seeds", "mean_best_val_accuracy", "sd_best_val_accuracy",
            "mean_test_accuracy", "sd_test_accuracy", "mean_train_seconds",
            "sd_train_seconds", "parameters"])
        writer.writeheader()
        print("\nAGGREGATE RESULTS (sample SD across seeds)", flush=True)
        for name in names:
            subset = [r for r in rows if r["model"] == name]
            def mean_sd(key):
                vals = np.array([float(r[key]) for r in subset])
                return float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.
            vm, vs = mean_sd("best_val_accuracy")
            tm, ts = mean_sd("test_accuracy")
            sm, ss = mean_sd("train_seconds")
            writer.writerow({
                "model": name, "n_seeds": len(subset),
                "mean_best_val_accuracy": vm, "sd_best_val_accuracy": vs,
                "mean_test_accuracy": tm, "sd_test_accuracy": ts,
                "mean_train_seconds": sm, "sd_train_seconds": ss,
                "parameters": subset[0]["parameters"]})
            print(f"  {name:18s} best val {vm:.2%} ± {vs:.2%}; "
                  f"test {tm:.2%} ± {ts:.2%}; train {sm:.1f} ± {ss:.1f}s", flush=True)

    # Plot means and sample standard deviations for validation curves.
    history = list(csv.DictReader(open(history_path, newline="")))
    fig, ax = plt.subplots(figsize=(9, 5))
    for name in names:
        curves = []
        for seed in seeds:
            records = [r for r in history
                       if r["model"] == name and int(r["seed"]) == seed]
            records.sort(key=lambda r: int(r["epoch"]))
            curves.append([float(r["val_accuracy"]) * 100 for r in records])
        arr = np.asarray(curves)
        x = np.arange(1, arr.shape[1] + 1)
        avg = arr.mean(axis=0)
        sd = arr.std(axis=0, ddof=1) if len(seeds) > 1 else np.zeros_like(avg)
        line, = ax.plot(x, avg, label=name.replace("_", " "))
        ax.fill_between(x, avg - sd, avg + sd, color=line.get_color(), alpha=0.15)
    ax.set(xlabel="Epoch", ylabel="Validation accuracy (%)",
           title=f"PathMNIST comparison ({len(seeds)} seeds; mean ± SD)")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    plot_path = f"{prefix}_validation_curves.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)
    print(f"Saved aggregate: {agg_path}; plot: {plot_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--train-size", type=int, default=1000)
    ap.add_argument("--val-size", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--data-seed", type=int, default=42,
                    help="Fixed subset seed shared by all model seeds")
    ap.add_argument("--print-every", type=int, default=10)
    ap.add_argument("--prefix", default="qnn_multiseed_40")
    args = ap.parse_args()
    if DATA_FLAG != "pathmnist" or NUM_CLASSES != 9:
        ap.error("Requires pathmnist with nine classes")
    if min(args.epochs, args.train_size, args.val_size, args.batch_size,
           args.print_every) < 1 or not args.seeds or len(set(args.seeds)) != len(args.seeds):
        ap.error("Positive sizes/epochs and distinct seeds required")
    torch.set_num_threads(1)
    train_subset, val_loader, test_loader, test_count = datasets(
        args.data_seed, args.train_size, args.val_size, args.batch_size)
    print(f"PathMNIST: {len(train_subset)} train, {args.val_size} validation, "
          f"{test_count} untouched official test; seeds={args.seeds}", flush=True)
    history_path = f"{args.prefix}_history.csv"
    summary_path = f"{args.prefix}_per_seed.csv"
    with open(history_path, "w", newline="") as hf, \
         open(summary_path, "w", newline="") as sf:
        hw = csv.DictWriter(hf, fieldnames=[
            "seed", "model", "epoch", "parameters", "train_loss",
            "train_accuracy", "val_loss", "val_accuracy",
            "epoch_train_seconds", "cumulative_train_seconds", "quantum_gradient_norm"])
        sw = csv.DictWriter(sf, fieldnames=[
            "seed", "model", "parameters", "best_epoch", "best_val_accuracy",
            "best_val_loss", "test_accuracy", "test_loss",
            "train_seconds", "checkpoint"])
        hw.writeheader()
        sw.writeheader()
        for seed in args.seeds:
            seed_all(seed)
            classical = ClassicalCNN()
            train_one("classical_cnn", classical, seed, train_subset, val_loader,
                      test_loader, args, hw, sw)
            # Keep same hybrid initialization except mapped rotation angles.
            seed_all(seed + 10_000)
            random_qnn = HybridQNN()
            mapped_qnn = copy.deepcopy(random_qnn)
            with torch.no_grad():
                for model in (random_qnn, mapped_qnn):
                    model.features.load_state_dict(classical.features.state_dict())
                    model.pre_quantum.load_state_dict(classical.pre_quantum.state_dict())
                source = classical.hidden.bias.detach().clone()
                mapped_qnn.quantum.weights.copy_(
                    (torch.pi * torch.tanh(source)).reshape_as(mapped_qnn.quantum.weights))
            print(f"Seed {seed}: random angle norm="
                  f"{random_qnn.quantum.weights.detach().norm().item():.4f}; "
                  f"mapped={mapped_qnn.quantum.weights.detach().norm().item():.4f}",
                  flush=True)
            train_one("hybrid_random", random_qnn, seed, train_subset, val_loader,
                      test_loader, args, hw, sw)
            train_one("hybrid_mapped", mapped_qnn, seed, train_subset, val_loader,
                      test_loader, args, hw, sw)
            hf.flush()
            sf.flush()
    aggregate_and_plot(args.prefix, summary_path, history_path, args.seeds)
    print("\nNote: single fixed 1000/200 subset across seeds; "
          "mapped initialization is heuristic, not function preserving. "
          "No claim of quantum advantage.", flush=True)


if __name__ == "__main__":
    main()

