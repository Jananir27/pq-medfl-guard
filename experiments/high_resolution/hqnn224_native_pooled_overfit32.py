import csv
import random
import time
from pathlib import Path

import medmnist
import numpy as np
import torch
import torch.nn as nn

from medmnist import INFO
from torchvision import transforms
from torch.utils.data import DataLoader, Subset

from experiments.high_resolution.hqnn224_native_pooled import (
    HQNN224NativePooled
)

SEED = 42
MAX_EPOCHS = 400
BATCH_SIZE = 8
LR = 0.003

RESULT_DIR = Path(
    "results/high_resolution/native224_pooled32"
)
CHECKPOINT_DIR = Path(
    "checkpoints/high_resolution/native224_pooled32"
)

RESULT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = RESULT_DIR / "history.csv"
CHECKPOINT_PATH = CHECKPOINT_DIR / "seed42_best.pt"

if CSV_PATH.exists() or CHECKPOINT_PATH.exists():
    raise SystemExit(
        "Previous results exist. Refusing to overwrite."
    )

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,) * 3, (0.5,) * 3)
])

dataset_class = getattr(
    medmnist, INFO["pathmnist"]["python_class"]
)

dataset = dataset_class(
    split="train",
    size=224,
    transform=transform,
    download=True
)

indices = np.random.default_rng(SEED).choice(
    len(dataset), 32, replace=False
).tolist()

subset = Subset(dataset, indices)

train_loader = DataLoader(
    subset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=torch.Generator().manual_seed(SEED),
    num_workers=0
)

eval_loader = DataLoader(
    subset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

model = HQNN224NativePooled()

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(), lr=LR
)

parameters = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("NATIVE HQNN-224 POOLED OVERFIT-32", flush=True)
print("Input resolution: 224x224", flush=True)
print("Trainable parameters:", parameters, flush=True)
print("Maximum epochs:", MAX_EPOCHS, flush=True)
print("Learning rate:", LR, flush=True)

first_image, _ = subset[0]
assert tuple(first_image.shape) == (3, 224, 224)

best_accuracy = -1.0
best_loss = float("inf")
history = []

start = time.perf_counter()

for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    loss_sum = 0.0
    total = 0

    for images, labels in train_loader:
        labels = labels.view(-1).long()

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss at epoch {epoch}"
            )

        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * len(labels)
        total += len(labels)

    train_loss = loss_sum / total

    model.eval()
    predictions = []
    targets = []

    with torch.no_grad():
        for images, labels in eval_loader:
            logits = model(images)

            predictions.extend(
                logits.argmax(dim=1).tolist()
            )
            targets.extend(
                labels.view(-1).long().tolist()
            )

    predictions = np.asarray(predictions)
    targets = np.asarray(targets)

    accuracy = float(
        np.mean(predictions == targets)
    )

    class_counts = np.bincount(
        predictions, minlength=9
    ).tolist()

    record = {
        "epoch": epoch,
        "train_loss": train_loss,
        "train_accuracy": accuracy,
        "predicted_classes": len(set(predictions.tolist())),
        "elapsed_seconds": time.perf_counter() - start,
    }

    history.append(record)

    improved = (
        accuracy > best_accuracy
        or (
            accuracy == best_accuracy
            and train_loss < best_loss
        )
    )

    if improved:
        best_accuracy = accuracy
        best_loss = train_loss

        torch.save(
            model.state_dict(),
            CHECKPOINT_PATH
        )

    if epoch == 1 or epoch % 10 == 0 or accuracy == 1.0:
        with CSV_PATH.open("w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=record.keys()
            )
            writer.writeheader()
            writer.writerows(history)

        print(
            f"Epoch {epoch:3d}/{MAX_EPOCHS} | "
            f"Loss {train_loss:.4f} | "
            f"Train Acc {accuracy*100:.2f}% | "
            f"Classes {len(set(predictions.tolist()))} | "
            f"Counts {class_counts} | "
            f"Elapsed {record['elapsed_seconds']:.1f}s",
            flush=True
        )

    if accuracy == 1.0:
        print(
            "SUCCESS: ALL 32 IMAGES MEMORIZED",
            flush=True
        )
        break

print("\nEXPERIMENT SUMMARY", flush=True)
print("Best training accuracy:",
      f"{best_accuracy*100:.2f}%", flush=True)
print("Epochs completed:", epoch, flush=True)
print("Total seconds:",
      round(time.perf_counter()-start, 2),
      flush=True)
print("Checkpoint:", CHECKPOINT_PATH, flush=True)
print("CSV:", CSV_PATH, flush=True)
print("EXPERIMENT COMPLETED", flush=True)
