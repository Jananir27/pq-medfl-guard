import argparse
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
from model_qnn import HybridQNN


class HighResHybridQNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.highres_stem = nn.Sequential(
            nn.Conv2d(3, 8, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 8, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 3, 3, stride=2, padding=1),
            nn.Sigmoid(),
        )
        self.hqnn = HybridQNN()

    def forward(self, x):
        return self.hqnn(self.highres_stem(x))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)

    output = Path("results/high_resolution")
    checkpoint_dir = Path("checkpoints/high_resolution")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    history_path = output / "hqnn224_overfit32_history.csv"
    checkpoint_path = (
        checkpoint_dir / "hqnn224_overfit32_seed42.pt"
    )

    if not args.resume and (
        history_path.exists() or checkpoint_path.exists()
    ):
        raise SystemExit(
            "Existing experiment detected. "
            "Use --resume to continue without overwriting it."
        )

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5],
        ),
    ])

    info = INFO[DATA_FLAG]
    data_class = getattr(medmnist, info["python_class"])

    dataset = data_class(
        split="train",
        size=224,
        mmap_mode="r",
        transform=transform,
        download=True,
    )

    labels = np.asarray(dataset.labels).reshape(-1)
    rng = np.random.default_rng(42)

    # 32 samples across all nine classes.
    indices = []
    for class_id in range(9):
        candidates = np.flatnonzero(labels == class_id)
        count = 4 if class_id < 5 else 3
        indices.extend(
            rng.choice(
                candidates,
                size=count,
                replace=False,
            ).tolist()
        )

    assert len(indices) == 32

    subset = Subset(dataset, indices)
    loader = DataLoader(
        subset,
        batch_size=4,
        shuffle=True,
        num_workers=0,
    )

    model = HighResHybridQNN()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.003,
    )
    criterion = nn.CrossEntropyLoss()

    history = []
    start_epoch = 1

    if args.resume:
        if not checkpoint_path.exists():
            raise SystemExit("No checkpoint available to resume")

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        if checkpoint["indices"] != indices:
            raise SystemExit("Dataset selection mismatch")

        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = checkpoint["epoch"] + 1

        with history_path.open(newline="") as f:
            history = list(csv.DictReader(f))

        if len(history) != start_epoch - 1:
            raise SystemExit("History/checkpoint epoch mismatch")

    print("Dataset: PathMNIST-224")
    print("Samples:", len(subset))
    print("Class counts:",
          np.bincount(labels[indices], minlength=9).tolist())
    print("Starting epoch:", start_epoch)
    print("Target total epochs:", args.epochs)
    print("Device: CPU")

    session_start = time.perf_counter()
    cumulative_seconds = sum(
        float(row.get('epoch_seconds') or 0)
        for row in history
    )

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        total_loss = 0.0
        total_correct = 0
        quantum_grad_max = 0.0

        for images, batch_labels in loader:
            batch_labels = batch_labels.view(-1).long()

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, batch_labels)

            assert torch.isfinite(loss)
            loss.backward()

            qgrad = model.hqnn.quantum.weights.grad
            assert qgrad is not None
            assert torch.isfinite(qgrad).all()

            quantum_grad_max = max(
                quantum_grad_max,
                qgrad.abs().max().item(),
            )

            optimizer.step()

            total_loss += loss.item() * len(batch_labels)
            total_correct += (
                logits.argmax(dim=1) == batch_labels
            ).sum().item()

        epoch_seconds = time.perf_counter() - epoch_start
        cumulative_seconds += epoch_seconds
        average_loss = total_loss / len(subset)
        train_accuracy = total_correct / len(subset)

        history.append({
            "epoch": epoch,
            "train_loss": average_loss,
            "train_accuracy": train_accuracy,
            "quantum_grad_max": quantum_grad_max,
            "epoch_seconds": epoch_seconds,
            "cumulative_train_seconds": cumulative_seconds,
        })

        with history_path.open("w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=[
                    "epoch",
                    "train_loss",
                    "train_accuracy",
                    "quantum_grad_max",
                    "epoch_seconds",
                    "cumulative_train_seconds",
                ]
            )
            writer.writeheader()
            writer.writerows(history)

        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "indices": indices,
            "image_size": 224,
            "seed": 42,
        }, checkpoint_path)

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"Epoch {epoch:3d} | "
                f"Loss {average_loss:.4f} | "
                f"Train accuracy {train_accuracy*100:.2f}% | "
                f"Quantum grad {quantum_grad_max:.6f} | "
                f"Time {epoch_seconds:.2f}s | "
                f"Cumulative {cumulative_seconds/60:.2f}min",
                flush=True,
            )

    # Evaluate the final model on the same 32 images.
    model.eval()
    evaluation_loader = DataLoader(
        subset, batch_size=4, shuffle=False
    )

    correct = 0
    with torch.no_grad():
        for images, batch_labels in evaluation_loader:
            predictions = model(images).argmax(dim=1)
            correct += (
                predictions == batch_labels.view(-1)
            ).sum().item()

    final_accuracy = correct / len(subset)

    session_seconds = time.perf_counter() - session_start
    print("\nFINAL 32-IMAGE OVERFIT TEST")
    print(f"Session training time: {session_seconds:.2f} seconds")
    print(f"Session training time: {session_seconds/60:.2f} minutes")
    print(f"Recorded cumulative epoch time: {cumulative_seconds/60:.2f} minutes")
    print(f"Accuracy: {final_accuracy*100:.2f}%")
    print("History:", history_path)
    print("Checkpoint:", checkpoint_path)
    print("NOTE: Training accuracy is not test accuracy.")


if __name__ == "__main__":
    main()
