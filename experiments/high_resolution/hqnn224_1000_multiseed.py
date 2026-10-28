import copy
import os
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
from sklearn.metrics import f1_score

from config import DATA_FLAG
from model_qnn import HybridQNN

SEED = int(os.environ.get("HQNN_SEED", "42"))
DATA_SEED = 42
EPOCHS = 20
TRAIN_SIZE = 1000
VAL_SIZE = 200

RESULTS = Path(f"results/high_resolution/multiseed_1000/seed{SEED}")
CHECKPOINTS = Path(f"checkpoints/high_resolution/multiseed_1000/seed{SEED}")

RESULTS.mkdir(parents=True, exist_ok=True)
CHECKPOINTS.mkdir(parents=True, exist_ok=True)


class DirectHQNN(nn.Module):
    def __init__(self, hqnn):
        super().__init__()
        self.hqnn = hqnn

    def forward(self, x):
        x = F.interpolate(
            x, size=(28, 28),
            mode="bilinear", align_corners=False
        )
        return self.hqnn(x)


class ResidualHQNN(nn.Module):
    def __init__(self, hqnn):
        super().__init__()
        self.hqnn = hqnn

        self.stem = nn.Sequential(
            nn.Conv2d(3, 8, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 8, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 3, 3, stride=2, padding=1),
        )

        nn.init.zeros_(self.stem[-1].weight)
        nn.init.zeros_(self.stem[-1].bias)

    def forward(self, x):
        base = F.interpolate(
            x, size=(28, 28),
            mode="bilinear", align_corners=False
        )
        correction = 0.25 * torch.tanh(self.stem(x))
        return self.hqnn(base + correction)


def evaluate(model, loader):
    model.eval()
    correct = 0
    predictions = []
    actual = []

    with torch.no_grad():
        for x, y in loader:
            y = y.view(-1).long()
            predicted = model(x).argmax(dim=1)

            correct += (predicted == y).sum().item()
            predictions.extend(predicted.tolist())
            actual.extend(y.tolist())

    accuracy = correct / len(actual)
    macro_f1 = f1_score(
        actual, predictions,
        labels=list(range(9)),
        average="macro",
        zero_division=0,
    )
    return accuracy, macro_f1


def train(name, model, train_data, val_data,
          train_indices, val_indices):

    history_path = RESULTS / f"{name}_history.csv"
    checkpoint_path = CHECKPOINTS / f"{name}_best.pt"

    if history_path.exists() or checkpoint_path.exists():
        raise SystemExit(f"STOP: Outputs already exist for {name}")

    train_loader = DataLoader(
        Subset(train_data, train_indices),
        batch_size=8,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(555 + SEED - 42),
    )

    val_loader = DataLoader(
        Subset(val_data, val_indices),
        batch_size=16,
        shuffle=False,
        num_workers=0,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    criterion = nn.CrossEntropyLoss()

    parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print(f"\nMODEL: {name}")
    print("Parameters:", parameters, flush=True)

    training_seconds = 0.0
    validation_seconds = 0.0
    best_f1 = -1.0
    best_epoch = 0

    fields = [
        "epoch", "train_loss", "train_accuracy",
        "val_accuracy", "val_macro_f1",
        "train_seconds", "val_seconds",
        "cumulative_train_seconds",
    ]
    history = []
    wall_start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        start = time.perf_counter()
        model.train()

        loss_sum = 0.0
        correct = 0

        for images, labels in train_loader:
            labels = labels.view(-1).long()

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")

            loss.backward()
            optimizer.step()

            loss_sum += loss.item() * len(labels)
            correct += (
                logits.argmax(1) == labels
            ).sum().item()

        train_seconds = time.perf_counter() - start
        training_seconds += train_seconds

        val_start = time.perf_counter()
        val_accuracy, val_f1 = evaluate(model, val_loader)
        val_seconds = time.perf_counter() - val_start
        validation_seconds += val_seconds

        row = {
            "epoch": epoch,
            "train_loss": loss_sum / TRAIN_SIZE,
            "train_accuracy": correct / TRAIN_SIZE,
            "val_accuracy": val_accuracy,
            "val_macro_f1": val_f1,
            "train_seconds": train_seconds,
            "val_seconds": val_seconds,
            "cumulative_train_seconds": training_seconds,
        }
        history.append(row)

        with history_path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(history)

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch

            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "train_indices": train_indices,
                "val_indices": val_indices,
                "seed": SEED,
                "val_macro_f1": val_f1,
                "val_accuracy": val_accuracy,
                "parameters": parameters,
            }, checkpoint_path)

        print(
            f"{name} | Epoch {epoch:2d}/{EPOCHS} | "
            f"Loss {row['train_loss']:.4f} | "
            f"Train {row['train_accuracy']*100:.2f}% | "
            f"Val {val_accuracy*100:.2f}% | "
            f"F1 {val_f1:.4f} | "
            f"Train time {train_seconds:.2f}s",
            flush=True,
        )

    print(f"\nFINAL SUMMARY: {name}")
    print(f"Best validation macro-F1: {best_f1:.4f}")
    print(f"Best epoch: {best_epoch}")
    print(f"Training duration: {training_seconds:.2f}s")
    print(f"Validation duration: {validation_seconds:.2f}s")
    print(f"Model-run wall duration: {time.perf_counter()-wall_start:.2f}s")
    print("History:", history_path)
    print("Checkpoint:", checkpoint_path, flush=True)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)

    if DATA_FLAG != "pathmnist":
        raise SystemExit("This experiment requires DATA_FLAG=pathmnist")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            [0.5] * 3, [0.5] * 3,
        ),
    ])

    data_class = getattr(
        medmnist, INFO[DATA_FLAG]["python_class"]
    )

    kwargs = dict(
        size=224,
        mmap_mode="r",
        transform=transform,
        download=True,
    )

    train_data = data_class(split="train", **kwargs)
    val_data = data_class(split="val", **kwargs)

    rng = np.random.default_rng(DATA_SEED)
    train_indices = rng.choice(
        len(train_data), TRAIN_SIZE, replace=False
    ).tolist()
    val_indices = rng.choice(
        len(val_data), VAL_SIZE, replace=False
    ).tolist()

    base_hqnn = HybridQNN()

    direct = DirectHQNN(copy.deepcopy(base_hqnn))
    residual = ResidualHQNN(copy.deepcopy(base_hqnn))

    assert all(
        torch.equal(
            direct.hqnn.state_dict()[key],
            residual.hqnn.state_dict()[key],
        )
        for key in direct.hqnn.state_dict()
    )

    print("PathMNIST resolution: 224x224")
    print("Train samples:", TRAIN_SIZE)
    print("Validation samples:", VAL_SIZE)
    print("Official train/validation splits")
    print("Matched initial HQNN weights")
    print("CPU training", flush=True)

    for name, model in [
        ("direct_hqnn", direct),
        ("residual_hqnn", residual),
    ]:
        train(
            name, model, train_data, val_data,
            train_indices, val_indices,
        )


if __name__ == "__main__":
    main()
