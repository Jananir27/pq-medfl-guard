import csv
import random
import time
from pathlib import Path

import medmnist
import numpy as np
import torch
import torch.nn as nn
from medmnist import INFO
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from config import DATA_FLAG
from experiments.high_resolution.hqnn224_overfit32 import HighResHybridQNN

SEED = 42
EPOCHS = 200
BATCH_SIZE = 4

result_dir = Path("results/high_resolution")
checkpoint_dir = Path("checkpoints/high_resolution")

history_path = result_dir / "hqnn224_wide_tanh_overfit32_history.csv"
checkpoint_path = checkpoint_dir / "hqnn224_wide_tanh_overfit32_seed42.pt"

original_checkpoint = (
    checkpoint_dir / "hqnn224_overfit32_seed42.pt"
)

if history_path.exists() or checkpoint_path.exists():
    raise SystemExit(
        "STOP: Tanh experiment already exists. "
        "Existing files will not be overwritten."
    )

start_wall = time.perf_counter()

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)

original = torch.load(
    original_checkpoint,
    map_location="cpu",
    weights_only=False,
)

indices = original["indices"]

assert len(indices) == 32
assert original["epoch"] == 200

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
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
)

model = HighResHybridQNN()

assert isinstance(model.highres_stem[-1], nn.Sigmoid)

# Wider CNN stem with the original quantum circuit
model.highres_stem = nn.Sequential(
    nn.Conv2d(3, 16, 3, stride=2, padding=1),
    nn.ReLU(),
    nn.Conv2d(16, 32, 3, stride=2, padding=1),
    nn.ReLU(),
    nn.Conv2d(32, 64, 3, stride=2, padding=1),
    nn.ReLU(),
    nn.Conv2d(64, 3, kernel_size=1),
    nn.Tanh(),
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.003,
)

criterion = nn.CrossEntropyLoss()

parameter_count = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

assert parameter_count > 5628

print("Experiment: HQNN-224 Wider CNN Tanh stem")
print("Samples:", len(subset))
print("Epochs:", EPOCHS)
print("Seed:", SEED)
print("Parameters:", parameter_count)
print("Hardware: CPU")
print("Original checkpoint preserved")
print(flush=True)

history = []
total_epoch_time = 0.0

fieldnames = [
    "epoch",
    "train_loss",
    "train_accuracy",
    "quantum_grad_max",
    "epoch_seconds",
    "cumulative_train_seconds",
]

for epoch in range(1, EPOCHS + 1):
    start_epoch = time.perf_counter()

    model.train()
    total_loss = 0.0
    correct = 0
    quantum_grad_max = 0.0

    for images, labels in loader:
        labels = labels.view(-1).long()

        optimizer.zero_grad()

        logits = model(images)
        loss = criterion(logits, labels)

        assert torch.isfinite(loss)

        loss.backward()

        grad = model.hqnn.quantum.weights.grad
        assert grad is not None
        assert torch.isfinite(grad).all()

        quantum_grad_max = max(
            quantum_grad_max,
            grad.abs().max().item(),
        )

        optimizer.step()

        total_loss += loss.item() * len(labels)
        correct += (
            logits.argmax(dim=1) == labels
        ).sum().item()

    epoch_seconds = time.perf_counter() - start_epoch
    total_epoch_time += epoch_seconds

    accuracy = correct / len(subset)
    average_loss = total_loss / len(subset)

    history.append({
        "epoch": epoch,
        "train_loss": average_loss,
        "train_accuracy": accuracy,
        "quantum_grad_max": quantum_grad_max,
        "epoch_seconds": epoch_seconds,
        "cumulative_train_seconds": total_epoch_time,
    })

    if epoch == 1 or epoch % 10 == 0:
        print(
            f"Epoch {epoch:3d} | "
            f"Loss {average_loss:.4f} | "
            f"Accuracy {accuracy*100:.2f}% | "
            f"Q-grad {quantum_grad_max:.6f} | "
            f"Epoch {epoch_seconds:.2f}s | "
            f"Train {total_epoch_time:.2f}s",
            flush=True,
        )

    if epoch % 10 == 0 or epoch == EPOCHS:
        with history_path.open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames,
            )
            writer.writeheader()
            writer.writerows(history)

        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "indices": indices,
            "seed": SEED,
            "activation": "tanh",
        }, checkpoint_path)

model.eval()
correct = 0

with torch.no_grad():
    for images, labels in DataLoader(
        subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    ):
        predictions = model(images).argmax(dim=1)
        correct += (
            predictions == labels.view(-1)
        ).sum().item()

total_wall = time.perf_counter() - start_wall

print("\nFINAL TANH HQNN-224 RESULTS")
print(f"Full training-set accuracy: {correct/32*100:.2f}%")
print(f"Training epoch time: {total_epoch_time:.2f}s")
print(f"Total wall-clock time: {total_wall:.2f}s")
print(f"Average epoch time: {total_epoch_time/EPOCHS:.3f}s")
print("History:", history_path)
print("Checkpoint:", checkpoint_path)
