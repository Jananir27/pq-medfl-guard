import copy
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
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from config import DATA_FLAG
from model_qnn import HybridQNN

SEED = 42
EPOCHS = 200

OUT = Path("results/high_resolution")
CKPT = Path("checkpoints/high_resolution")
OUT.mkdir(parents=True, exist_ok=True)
CKPT.mkdir(parents=True, exist_ok=True)


class DirectHQNN(nn.Module):
    def __init__(self, hqnn):
        super().__init__()
        self.hqnn = hqnn

    def forward(self, images):
        x = F.interpolate(
            images, size=(28, 28),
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

        # Start with zero residual, preserving the direct path.
        nn.init.zeros_(self.stem[-1].weight)
        nn.init.zeros_(self.stem[-1].bias)

    def forward(self, images):
        base = F.interpolate(
            images, size=(28, 28),
            mode="bilinear", align_corners=False
        )
        correction = 0.25 * torch.tanh(self.stem(images))
        return self.hqnn(base + correction)


def run(name, model, dataset, indices):
    history_path = OUT / f"{name}_history.csv"
    checkpoint_path = CKPT / f"{name}.pt"

    if history_path.exists() or checkpoint_path.exists():
        raise SystemExit(f"STOP: Existing output for {name}")

    torch.manual_seed(777)

    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=4,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(555),
    )

    eval_loader = DataLoader(
        Subset(dataset, indices),
        batch_size=4,
        shuffle=False,
        num_workers=0,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    criterion = nn.CrossEntropyLoss()

    history = []
    training_seconds = 0.0
    wall_start = time.perf_counter()

    parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print(
        f"\nMODEL: {name} | Parameters: {parameters}",
        flush=True
    )

    fields = [
        "epoch",
        "train_loss",
        "train_accuracy",
        "epoch_seconds",
        "cumulative_train_seconds",
    ]

    for epoch in range(1, EPOCHS + 1):
        start = time.perf_counter()
        model.train()

        loss_sum = 0.0
        correct = 0

        for images, labels in loader:
            labels = labels.view(-1).long()

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)

            assert torch.isfinite(loss)
            loss.backward()

            optimizer.step()

            loss_sum += loss.item() * len(labels)
            correct += (
                outputs.argmax(1) == labels
            ).sum().item()

        elapsed = time.perf_counter() - start
        training_seconds += elapsed

        history.append({
            "epoch": epoch,
            "train_loss": loss_sum / 32,
            "train_accuracy": correct / 32,
            "epoch_seconds": elapsed,
            "cumulative_train_seconds": training_seconds,
        })

        if epoch % 20 == 0:
            print(
                f"{name} | Epoch {epoch:3d} | "
                f"Loss {loss_sum/32:.4f} | "
                f"Accuracy {100*correct/32:.2f}% | "
                f"Training {training_seconds:.2f}s",
                flush=True
            )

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
                "model_name": name,
            }, checkpoint_path)

    model.eval()
    correct = 0

    with torch.no_grad():
        for images, labels in eval_loader:
            predictions = model(images).argmax(1)
            correct += (
                predictions == labels.view(-1)
            ).sum().item()

    accuracy = 100 * correct / 32
    wall_seconds = time.perf_counter() - wall_start

    print(f"\nFINAL {name}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Training time: {training_seconds:.2f}s")
    print(f"Average epoch: {training_seconds/EPOCHS:.3f}s")
    print(f"Model-run wall time: {wall_seconds:.2f}s")
    print(flush=True)

    return accuracy, training_seconds, wall_seconds


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)

    reference = torch.load(
        CKPT / "hqnn224_overfit32_seed42.pt",
        map_location="cpu",
        weights_only=False,
    )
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

    # Exactly the same initial HQNN for both runs.
    base_hqnn = HybridQNN()

    direct = DirectHQNN(copy.deepcopy(base_hqnn))
    residual = ResidualHQNN(copy.deepcopy(base_hqnn))

    direct_state = direct.hqnn.state_dict()
    residual_state = residual.hqnn.state_dict()

    assert all(
        torch.equal(direct_state[k], residual_state[k])
        for k in direct_state
    )

    print("PASS: Matched initial HQNN weights")
    print("PASS: Same 32 image indices")
    print("Training epochs:", EPOCHS, flush=True)

    for name, model in [
        ("hqnn224_matched_direct28", direct),
        ("hqnn224_residual_stem", residual),
    ]:
        run(name, model, dataset, indices)


if __name__ == "__main__":
    main()
