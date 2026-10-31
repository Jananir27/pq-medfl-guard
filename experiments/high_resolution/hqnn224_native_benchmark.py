import csv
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

from experiments.high_resolution.hqnn224_native_model import HQNN224Native

SEED = 42
EPOCHS = 5
BATCH_SIZE = 8
LR = 0.003
DATA_FLAG = "pathmnist"

OUT = Path("results/high_resolution/native224_benchmark")
CSV_FILE = OUT / "seed42_5epochs.csv"

if CSV_FILE.exists():
    raise SystemExit(f"Results already exist: {CSV_FILE}")

OUT.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)

# No Resize or interpolate operation.
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,) * 3, (0.5,) * 3),
])

dataset_class = getattr(
    medmnist, INFO[DATA_FLAG]["python_class"]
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

rng = np.random.default_rng(SEED)
train_idx = rng.choice(len(train_data), 1000, replace=False)
val_idx = rng.choice(len(val_data), 200, replace=False)

train_loader = DataLoader(
    Subset(train_data, train_idx.tolist()),
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=torch.Generator().manual_seed(SEED),
    num_workers=0,
)

val_loader = DataLoader(
    Subset(val_data, val_idx.tolist()),
    batch_size=16,
    shuffle=False,
    num_workers=0,
)

model = HQNN224Native()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()

# Verify actual dataset resolution.
sample, _ = train_data[0]
assert tuple(sample.shape) == (3, 224, 224)

print("NATIVE HQNN-224 FIVE-EPOCH BENCHMARK", flush=True)
print("Original image shape:", tuple(sample.shape), flush=True)
print("Train samples:", len(train_loader.dataset), flush=True)
print("Validation samples:", len(val_loader.dataset), flush=True)
print("Parameters:", sum(p.numel() for p in model.parameters()), flush=True)

history = []
benchmark_start = time.perf_counter()

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_start = time.perf_counter()
    running_loss = 0.0
    total_train = 0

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
        total_train += len(labels)

    train_seconds = time.perf_counter() - train_start

    model.eval()
    val_start = time.perf_counter()
    predictions = []
    targets = []
    validation_loss = 0.0
    total_val = 0

    with torch.no_grad():
        for images, labels in val_loader:
            labels = labels.view(-1).long()
            logits = model(images)
            loss = criterion(logits, labels)

            validation_loss += loss.item() * len(labels)
            total_val += len(labels)

            predictions.extend(logits.argmax(1).tolist())
            targets.extend(labels.tolist())

    val_seconds = time.perf_counter() - val_start

    accuracy = float(
        np.mean(np.asarray(predictions) == np.asarray(targets))
    )

    macro_f1 = f1_score(
        targets,
        predictions,
        labels=list(range(9)),
        average="macro",
        zero_division=0,
    )

    record = {
        "epoch": epoch,
        "train_loss": running_loss / total_train,
        "val_loss": validation_loss / total_val,
        "val_accuracy": accuracy,
        "val_macro_f1": float(macro_f1),
        "train_seconds": train_seconds,
        "val_seconds": val_seconds,
    }

    history.append(record)

    with CSV_FILE.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=record.keys())
        writer.writeheader()
        writer.writerows(history)

    print(
        f"Epoch {epoch}/{EPOCHS} | "
        f"Train Loss {record['train_loss']:.4f} | "
        f"Val Loss {record['val_loss']:.4f} | "
        f"Acc {accuracy * 100:.2f}% | "
        f"Macro-F1 {macro_f1:.4f} | "
        f"Train {train_seconds:.2f}s | "
        f"Val {val_seconds:.2f}s",
        flush=True,
    )

print("\nBENCHMARK COMPLETED", flush=True)
print("Average training seconds per epoch:",
      np.mean([x["train_seconds"] for x in history]))
print("Average validation seconds per epoch:",
      np.mean([x["val_seconds"] for x in history]))
print("Five-epoch elapsed time:",
      time.perf_counter() - benchmark_start)
print("Results:", CSV_FILE)
