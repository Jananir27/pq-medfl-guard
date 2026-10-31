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

from medmnist import INFO
from torchvision import transforms
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import f1_score

from config import DATA_FLAG
from experiments.high_resolution.hqnn224_native_pooled import HQNN224NativePooled

SEED = int(os.environ.get("HQNN_SEED", "42"))
CLIENTS = 5
ROUNDS = int(os.environ.get("HQNN_ROUNDS", "10"))
LOCAL_EPOCHS = 2
TRAIN_SIZE = 1000
VAL_SIZE = 200

OUT = Path(f"results/high_resolution/native224_fedavg_plaintext/seed{SEED}_rounds{ROUNDS}")
CKPT = Path(f"checkpoints/high_resolution/native224_fedavg_plaintext/seed{SEED}_rounds{ROUNDS}")
HISTORY = OUT / "plaintext_history.csv"
BEST = CKPT / "plaintext_best.pt"

if OUT.exists() or CKPT.exists():
    raise SystemExit("STOP: Existing experiment outputs found")

OUT.mkdir(parents=True, exist_ok=True)
CKPT.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)

if DATA_FLAG != "pathmnist":
    raise SystemExit("This experiment requires PathMNIST")

total_start = time.perf_counter()

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])

data_class = getattr(
    medmnist, INFO[DATA_FLAG]["python_class"]
)

kwargs = dict(
    size=224,
    mmap_mode="r",
    download=True,
    transform=transform,
)

train_dataset = data_class(split="train", **kwargs)
val_dataset = data_class(split="val", **kwargs)

# Match the earlier 1,000/200-image selection.
rng = np.random.default_rng(42)
train_indices = rng.choice(
    len(train_dataset), TRAIN_SIZE, replace=False
).tolist()
val_indices = rng.choice(
    len(val_dataset), VAL_SIZE, replace=False
).tolist()

# Five disjoint, equal-sized client partitions.
client_indices = [
    part.tolist()
    for part in np.array_split(
        np.array(train_indices), CLIENTS
    )
]

assert len(set(train_indices)) == TRAIN_SIZE
assert all(len(x) == 200 for x in client_indices)

global_model = HQNN224NativePooled()
criterion = nn.CrossEntropyLoss()

val_loader = DataLoader(
    Subset(val_dataset, val_indices),
    batch_size=16,
    shuffle=False,
    num_workers=0,
)

def evaluate(model):
    model.eval()
    predictions = []
    true_labels = []

    with torch.no_grad():
        for images, labels in val_loader:
            logits = model(images)
            predictions.extend(logits.argmax(1).tolist())
            true_labels.extend(labels.view(-1).long().tolist())

    predictions = np.asarray(predictions)
    true_labels = np.asarray(true_labels)

    accuracy = float(np.mean(predictions == true_labels))
    macro_f1 = float(f1_score(
        true_labels,
        predictions,
        labels=list(range(9)),
        average="macro",
        zero_division=0,
    ))

    return accuracy, macro_f1


def train_client(model, indices, round_number, client_number):
    loader = DataLoader(
        Subset(train_dataset, indices),
        batch_size=8,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(
            SEED + 1000 * round_number + client_number
        ),
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

    start = time.perf_counter()
    model.train()

    for _ in range(LOCAL_EPOCHS):
        for images, labels in loader:
            labels = labels.view(-1).long()

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")

            loss.backward()

            quantum_grad = model.quantum.weights.grad
            if quantum_grad is None:
                raise RuntimeError("Quantum gradient missing")
            if not torch.isfinite(quantum_grad).all():
                raise RuntimeError("Non-finite quantum gradient")

            optimizer.step()

    elapsed = time.perf_counter() - start

    state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }

    return state, elapsed


def fedavg(states, sample_counts):
    total_samples = sum(sample_counts)
    averaged = {}

    for key in states[0]:
        tensors = [s[key] for s in states]

        if torch.is_floating_point(tensors[0]) or tensors[0].is_complex():
            averaged[key] = sum(
                tensor * (count / total_samples)
                for tensor, count in zip(tensors, sample_counts)
            )
        else:
            averaged[key] = tensors[0].clone()

    return averaged


print("FEDERATED HQNN-224: PLAINTEXT FedAvg")
print("Clients:", CLIENTS)
print("Images per client:", TRAIN_SIZE // CLIENTS)
print("Validation images:", VAL_SIZE)
print("Rounds:", ROUNDS)
print("Local epochs:", LOCAL_EPOCHS)
print("Model: Native pooled HQNN-224")
print("Security: None (plaintext baseline)")
print("Parameters:", sum(
    p.numel() for p in global_model.parameters()
    if p.requires_grad
), flush=True)

fields = [
    "round", "val_accuracy", "val_macro_f1",
    "client_training_seconds",
    "aggregation_seconds",
    "validation_seconds",
    "round_seconds",
    "cumulative_seconds",
]

history = []
best_f1 = -1.0

for round_number in range(1, ROUNDS + 1):
    round_start = time.perf_counter()

    client_states = []
    sample_counts = []
    client_times = []

    for client_number, indices in enumerate(client_indices):
        # Every client starts this round with the same global weights.
        local_model = HQNN224NativePooled()
        local_model.load_state_dict(global_model.state_dict())

        state, elapsed = train_client(
            local_model,
            indices,
            round_number,
            client_number,
        )

        client_states.append(state)
        sample_counts.append(len(indices))
        client_times.append(elapsed)

        print(
            f"Round {round_number:2d} | "
            f"Client {client_number + 1} | "
            f"Train {elapsed:.2f}s",
            flush=True,
        )

    aggregate_start = time.perf_counter()

    old_q = global_model.quantum.weights.detach().clone()
    averaged = fedavg(client_states, sample_counts)
    global_model.load_state_dict(averaged)

    aggregation_seconds = time.perf_counter() - aggregate_start

    q_delta = (
        global_model.quantum.weights.detach() - old_q
    ).abs().max().item()

    validation_start = time.perf_counter()
    val_acc, val_f1 = evaluate(global_model)
    validation_seconds = time.perf_counter() - validation_start

    row = {
        "round": round_number,
        "val_accuracy": val_acc,
        "val_macro_f1": val_f1,
        "client_training_seconds": sum(client_times),
        "aggregation_seconds": aggregation_seconds,
        "validation_seconds": validation_seconds,
        "round_seconds": time.perf_counter() - round_start,
        "cumulative_seconds": time.perf_counter() - total_start,
    }
    history.append(row)

    with HISTORY.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)

    if val_f1 > best_f1:
        best_f1 = val_f1

        torch.save({
            "round": round_number,
            "model_state": global_model.state_dict(),
            "client_indices": client_indices,
            "val_indices": val_indices,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "seed": SEED,
            "architecture": "HQNN224NativePooled",
            "aggregation": "FedAvg",
            "security": "plaintext",
        }, BEST)

    print(
        f"ROUND {round_number:2d}/{ROUNDS} | "
        f"Val Acc {val_acc*100:.2f}% | "
        f"Macro-F1 {val_f1:.4f} | "
        f"Quantum delta {q_delta:.6f} | "
        f"Train {sum(client_times):.2f}s | "
        f"Aggregate {aggregation_seconds:.4f}s | "
        f"Validate {validation_seconds:.2f}s | "
        f"Round {row['round_seconds']:.2f}s",
        flush=True,
    )

print("\nFEDERATED PLAINTEXT RESULTS")
print("Best validation macro-F1:", f"{best_f1:.4f}")
print("Best checkpoint:", BEST)
print("History:", HISTORY)
print(
    "Total wall-clock time:",
    f"{time.perf_counter() - total_start:.2f}s",
)
print("ALL FEDERATED ROUNDS COMPLETED", flush=True)
