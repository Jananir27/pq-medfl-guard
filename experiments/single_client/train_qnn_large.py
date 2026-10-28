import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import time
import random
import csv
import numpy as np
import torch
import medmnist

from medmnist import INFO
from torchvision import transforms
from torch.utils.data import DataLoader, Subset
from model_qnn import HybridQNN

# =====================================
# CONFIGURATION
# =====================================

SEED = 42
EPOCHS = 10
TRAIN_SAMPLES = 1000
VAL_SAMPLES = 200
BATCH_SIZE = 16
LEARNING_RATE = 0.003

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)

device = torch.device("cpu")

print("Starting larger PathMNIST experiment", flush=True)

# =====================================
# DATASET
# =====================================

info = INFO["pathmnist"]
DataClass = getattr(medmnist, info["python_class"])

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

train_dataset = DataClass(
    split="train",
    transform=transform,
    download=True
)

val_dataset = DataClass(
    split="val",
    transform=transform,
    download=True
)

rng = np.random.default_rng(SEED)

train_indices = rng.choice(
    len(train_dataset),
    TRAIN_SAMPLES,
    replace=False
)

val_indices = rng.choice(
    len(val_dataset),
    VAL_SAMPLES,
    replace=False
)

train_loader = DataLoader(
    Subset(train_dataset, train_indices),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    Subset(val_dataset, val_indices),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# =====================================
# MODEL
# =====================================

model = HybridQNN().to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

criterion = torch.nn.CrossEntropyLoss()

history = []

# =====================================
# TRAINING
# =====================================

for epoch in range(EPOCHS):
    start = time.perf_counter()

    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.view(-1).long().to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        n = labels.size(0)
        train_loss += loss.item() * n
        train_correct += (
            outputs.argmax(1) == labels
        ).sum().item()
        train_total += n

    # =================================
    # VALIDATION
    # =================================

    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.view(-1).long().to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            n = labels.size(0)
            val_loss += loss.item() * n
            val_correct += (
                outputs.argmax(1) == labels
            ).sum().item()
            val_total += n

    elapsed = time.perf_counter() - start

    metrics = {
        "epoch": epoch + 1,
        "train_loss": train_loss / train_total,
        "train_accuracy": 100 * train_correct / train_total,
        "val_loss": val_loss / val_total,
        "val_accuracy": 100 * val_correct / val_total,
        "seconds": elapsed
    }

    history.append(metrics)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {metrics['train_loss']:.4f} | "
        f"Train Acc: {metrics['train_accuracy']:.2f}% | "
        f"Val Loss: {metrics['val_loss']:.4f} | "
        f"Val Acc: {metrics['val_accuracy']:.2f}% | "
        f"Time: {elapsed:.1f}s",
        flush=True
    )

# =====================================
# SAVE RESULTS
# =====================================

torch.save(
    model.state_dict(),
    "hybrid_qnn_large.pt"
)

with open("qnn_large_history.csv", "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "epoch",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy",
            "seconds"
        ]
    )
    writer.writeheader()
    writer.writerows(history)

print("Experiment completed successfully!")

