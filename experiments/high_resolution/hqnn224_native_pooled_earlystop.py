import argparse
import csv
import json
import random
import time
from pathlib import Path

import medmnist
import numpy as np
import torch
import torch.nn as nn

from medmnist import INFO
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from experiments.high_resolution.hqnn224_native_pooled import (
    HQNN224NativePooled,
)

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max-epochs", type=int, default=1_000_000)
parser.add_argument("--patience", type=int, default=100)
args = parser.parse_args()

SEED = args.seed
MAX_EPOCHS = args.max_epochs
PATIENCE = args.patience
MIN_DELTA = 1e-4

if MAX_EPOCHS < 1 or PATIENCE < 1:
    parser.error("max-epochs and patience must be positive")

result_dir = Path(
    f"results/high_resolution/native224_earlystop/seed{SEED}"
)
checkpoint_dir = Path(
    f"checkpoints/high_resolution/native224_earlystop/seed{SEED}"
)

result_dir.mkdir(parents=True, exist_ok=True)
checkpoint_dir.mkdir(parents=True, exist_ok=True)

csv_path = result_dir / "history.csv"
summary_path = result_dir / "summary.json"
loss_checkpoint = checkpoint_dir / "best_val_loss.pt"
f1_checkpoint = checkpoint_dir / "best_macro_f1.pt"

if any(p.exists() for p in [
    csv_path, summary_path, loss_checkpoint, f1_checkpoint
]):
    raise SystemExit(
        "Existing experiment found. Refusing to overwrite results."
    )

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,) * 3, (0.5,) * 3),
])

dataset_class = getattr(
    medmnist, INFO["pathmnist"]["python_class"]
)

train_data = dataset_class(
    split="train",
    size=224,
    transform=transform,
    download=True,
)

val_data = dataset_class(
    split="val",
    size=224,
    transform=transform,
    download=True,
)

# Fixed sample selection for every model seed.
data_rng = np.random.default_rng(42)

train_indices = data_rng.choice(
    len(train_data), 1000, replace=False
).tolist()

val_indices = data_rng.choice(
    len(val_data), 200, replace=False
).tolist()

train_loader = DataLoader(
    Subset(train_data, train_indices),
    batch_size=8,
    shuffle=True,
    generator=torch.Generator().manual_seed(SEED),
    num_workers=0,
)

val_loader = DataLoader(
    Subset(val_data, val_indices),
    batch_size=16,
    shuffle=False,
    num_workers=0,
)

sample, _ = train_data[train_indices[0]]
assert tuple(sample.shape) == (3, 224, 224)

model = HQNN224NativePooled()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.003,
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=20,
    min_lr=1e-5,
)

criterion = nn.CrossEntropyLoss()

best_val_loss = float("inf")
best_val_loss_epoch = None
best_f1 = -1.0
best_f1_epoch = None
waiting = 0
start = time.perf_counter()

print("NATIVE HQNN-224 EARLY STOPPING", flush=True)
print(f"Seed: {SEED}", flush=True)
print(f"Maximum epochs: {MAX_EPOCHS}", flush=True)
print(f"Patience: {PATIENCE}", flush=True)
print("Train images: 1000 | Validation images: 200", flush=True)
print("Input: original 224x224, no explicit resize", flush=True)
print(
    "Trainable parameters:",
    sum(p.numel() for p in model.parameters()),
    flush=True,
)

columns = [
    "epoch", "train_loss", "val_loss",
    "val_accuracy", "val_macro_f1",
    "learning_rate", "train_seconds",
    "val_seconds", "elapsed_seconds",
]

with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()

for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    train_start = time.perf_counter()

    running_loss = 0.0
    train_total = 0

    for images, labels in train_loader:
        labels = labels.view(-1).long()

        optimizer.zero_grad()

        logits = model(images)
        loss = criterion(logits, labels)

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * len(labels)
        train_total += len(labels)

    train_seconds = time.perf_counter() - train_start

    model.eval()
    val_start = time.perf_counter()

    predictions = []
    targets = []
    val_loss_sum = 0.0
    val_total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            labels = labels.view(-1).long()

            logits = model(images)
            loss = criterion(logits, labels)

            val_loss_sum += loss.item() * len(labels)
            val_total += len(labels)

            predictions.extend(logits.argmax(1).tolist())
            targets.extend(labels.tolist())

    val_seconds = time.perf_counter() - val_start

    train_loss = running_loss / train_total
    val_loss = val_loss_sum / val_total

    accuracy = float(
        np.mean(np.asarray(predictions) == np.asarray(targets))
    )

    macro_f1 = float(f1_score(
        targets,
        predictions,
        labels=list(range(9)),
        average="macro",
        zero_division=0,
    ))

    if val_loss < best_val_loss - MIN_DELTA:
        best_val_loss = val_loss
        best_val_loss_epoch = epoch
        waiting = 0

        torch.save(model.state_dict(), loss_checkpoint)
    else:
        waiting += 1

    if macro_f1 > best_f1 + 1e-6:
        best_f1 = macro_f1
        best_f1_epoch = epoch

        torch.save(model.state_dict(), f1_checkpoint)

    lr = optimizer.param_groups[0]["lr"]
    scheduler.step(val_loss)

    record = {
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_accuracy": accuracy,
        "val_macro_f1": macro_f1,
        "learning_rate": lr,
        "train_seconds": train_seconds,
        "val_seconds": val_seconds,
        "elapsed_seconds": time.perf_counter() - start,
    }

    with csv_path.open("a", newline="") as f:
        csv.DictWriter(
            f, fieldnames=columns
        ).writerow(record)

    if epoch == 1 or epoch % 10 == 0:
        print(
            f"Epoch {epoch} | "
            f"Train Loss {train_loss:.4f} | "
            f"Val Loss {val_loss:.4f} | "
            f"Acc {accuracy*100:.2f}% | "
            f"F1 {macro_f1:.4f} | "
            f"LR {lr:.6f} | "
            f"Waiting {waiting}/{PATIENCE} | "
            f"Epoch Time {train_seconds+val_seconds:.2f}s",
            flush=True,
        )

    if waiting >= PATIENCE:
        print(
            f"EARLY STOPPING at epoch {epoch}",
            flush=True,
        )
        break

summary = {
    "seed": SEED,
    "architecture": "HQNN224NativePooled",
    "train_images": 1000,
    "validation_images": 200,
    "max_epochs": MAX_EPOCHS,
    "patience": PATIENCE,
    "epochs_completed": epoch,
    "best_validation_loss": best_val_loss,
    "best_validation_loss_epoch": best_val_loss_epoch,
    "best_validation_macro_f1": best_f1,
    "best_validation_macro_f1_epoch": best_f1_epoch,
    "total_wall_seconds": time.perf_counter() - start,
}

with summary_path.open("w") as f:
    json.dump(summary, f, indent=2)

print("\nTRAINING COMPLETED", flush=True)
print(json.dumps(summary, indent=2), flush=True)
print("Results:", result_dir, flush=True)
print("Checkpoints:", checkpoint_dir, flush=True)
