import csv
import random
import time
from pathlib import Path

import medmnist
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from medmnist import INFO
from torchvision import transforms
from torch.utils.data import DataLoader, Subset

from config import DATA_FLAG
from model_qnn import HybridQNN


SEED = 42
EPOCHS = 200

results = Path("results/high_resolution")
checkpoints = Path("checkpoints/high_resolution")

results.mkdir(parents=True, exist_ok=True)
checkpoints.mkdir(parents=True, exist_ok=True)

history_path = results / "hqnn28_matched32_history.csv"
checkpoint_path = checkpoints / "hqnn28_matched32.pt"

if history_path.exists() or checkpoint_path.exists():
    raise SystemExit("STOP: Existing control experiment found")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)

start_wall = time.perf_counter()

reference = torch.load(
    checkpoints / "hqnn224_overfit32_seed42.pt",
    map_location="cpu",
    weights_only=False,
)

assert reference["epoch"] == 200
indices = reference["indices"]
assert len(indices) == 32

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5],
    ),
])

data_class = getattr(
    medmnist,
    INFO[DATA_FLAG]["python_class"],
)

dataset = data_class(
    split="train",
    size=224,
    mmap_mode="r",
    transform=transform,
    download=True,
)

subset = Subset(dataset, indices)

loader = DataLoader(
    subset,
    batch_size=4,
    shuffle=True,
    num_workers=0,
)

model = HybridQNN()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.003,
)

criterion = nn.CrossEntropyLoss()

parameters = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Experiment: HQNN 28x28 control")
print("Source: Same 32 PathMNIST-224 images")
print("Input: Bilinear downsample to 28x28")
print("Epochs:", EPOCHS)
print("Parameters:", parameters)
print("Hardware: CPU", flush=True)

history = []
training_seconds = 0.0

fields = [
    "epoch",
    "train_loss",
    "train_accuracy",
    "quantum_grad_max",
    "epoch_seconds",
    "cumulative_train_seconds",
]

for epoch in range(1, EPOCHS + 1):
    epoch_start = time.perf_counter()

    model.train()
    loss_sum = 0.0
    correct = 0
    qgrad_max = 0.0

    for images, labels in loader:
        images = F.interpolate(
            images,
            size=(28, 28),
            mode="bilinear",
            align_corners=False,
        )
        labels = labels.view(-1).long()

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)

        assert torch.isfinite(loss)
        loss.backward()

        qgrad = model.quantum.weights.grad
        assert qgrad is not None
        assert torch.isfinite(qgrad).all()

        qgrad_max = max(
            qgrad_max,
            qgrad.abs().max().item(),
        )

        optimizer.step()

        loss_sum += loss.item() * len(labels)
        correct += (
            logits.argmax(1) == labels
        ).sum().item()

    elapsed = time.perf_counter() - epoch_start
    training_seconds += elapsed

    accuracy = correct / len(subset)
    average_loss = loss_sum / len(subset)

    history.append({
        "epoch": epoch,
        "train_loss": average_loss,
        "train_accuracy": accuracy,
        "quantum_grad_max": qgrad_max,
        "epoch_seconds": elapsed,
        "cumulative_train_seconds": training_seconds,
    })

    if epoch == 1 or epoch % 10 == 0:
        print(
            f"Epoch {epoch:3d} | "
            f"Loss {average_loss:.4f} | "
            f"Accuracy {accuracy*100:.2f}% | "
            f"Time {elapsed:.2f}s | "
            f"Cumulative {training_seconds:.2f}s",
            flush=True,
        )

    if epoch % 10 == 0:
        with history_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(history)

        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "indices": indices,
            "seed": SEED,
            "input_resolution": 28,
        }, checkpoint_path)

model.eval()
correct = 0

with torch.no_grad():
    for images, labels in DataLoader(
        subset,
        batch_size=4,
        shuffle=False,
    ):
        images = F.interpolate(
            images,
            size=(28, 28),
            mode="bilinear",
            align_corners=False,
        )
        predictions = model(images).argmax(1)
        correct += (
            predictions == labels.view(-1)
        ).sum().item()

print("\nFINAL 28x28 HQNN CONTROL")
print(f"Training-set accuracy: {100*correct/32:.2f}%")
print(f"Training epoch time: {training_seconds:.2f}s")
print(f"Total wall-clock time: {time.perf_counter()-start_wall:.2f}s")
print(f"Parameters: {parameters}")
print("History:", history_path)
print("Checkpoint:", checkpoint_path)
