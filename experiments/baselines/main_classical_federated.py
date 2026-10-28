import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import csv
import random
import time

import medmnist
import numpy as np
import torch
from medmnist import INFO
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from client_qnn import QNNClient
from src.cnn.model_classical_matched import MatchedClassicalCNN
from server import weighted_fedavg

# Experiment settings
SEED = 42
NUM_CLIENTS = 5
TRAIN_SAMPLES = 1000
VAL_SAMPLES = 200
ROUNDS = 40
BATCH_SIZE = 16
LEARNING_RATE = 0.003
LOCAL_EPOCHS = 1
DEVICE = torch.device("cpu")

MODEL_PATH = "federated_classical_matched_lr003_40rounds.pt"
HISTORY_PATH = "federated_classical_matched_lr003_40rounds_history.csv"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)

print("=" * 60)
print("FEDERATED MATCHED CLASSICAL CNN")
print("=" * 60)
print(f"Device: {DEVICE}")
print(f"Clients: {NUM_CLIENTS}")
print(f"Training samples: {TRAIN_SAMPLES}")
print(f"Validation samples: {VAL_SAMPLES}")
print(f"Communication rounds: {ROUNDS}")
print(f"Local epochs: {LOCAL_EPOCHS}")
print(f"Learning rate: {LEARNING_RATE}")

# PathMNIST data
info = INFO["pathmnist"]
DataClass = getattr(medmnist, info["python_class"])
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
])

train_dataset = DataClass(split="train", transform=transform, download=True)
val_dataset = DataClass(split="val", transform=transform, download=True)

rng = np.random.default_rng(SEED)
train_indices = rng.choice(len(train_dataset), TRAIN_SAMPLES, replace=False)
val_indices = rng.choice(len(val_dataset), VAL_SAMPLES, replace=False)
rng.shuffle(train_indices)
client_splits = np.array_split(train_indices, NUM_CLIENTS)

clients = []
for client_id, indices in enumerate(client_splits, start=1):
    loader = DataLoader(
        Subset(train_dataset, indices.tolist()),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )
    clients.append(QNNClient(
        client_id,
        loader,
        learning_rate=LEARNING_RATE,
        local_epochs=LOCAL_EPOCHS,
    ))
    print(f"Client {client_id}: {len(indices)} training images")

val_loader = DataLoader(
    Subset(val_dataset, val_indices.tolist()),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

global_model = MatchedClassicalCNN().to(DEVICE)
criterion = torch.nn.CrossEntropyLoss()
print(f"Trainable parameters: {sum(p.numel() for p in global_model.parameters())}")


def evaluate(model):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(DEVICE)
            labels = labels.view(-1).long().to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            n = labels.size(0)
            total_loss += loss.item() * n
            total_correct += (outputs.argmax(dim=1) == labels).sum().item()
            total_samples += n
    return total_loss / total_samples, 100.0 * total_correct / total_samples


initial_loss, initial_accuracy = evaluate(global_model)
print(f"Initial validation: loss={initial_loss:.4f}, accuracy={initial_accuracy:.2f}%")

history = []
print("\nStarting federated classical CNN training...", flush=True)
for round_number in range(1, ROUNDS + 1):
    start_time = time.perf_counter()
    print(f"\nFederated Round {round_number}/{ROUNDS}", flush=True)
    client_results = []
    for client in clients:
        result = client.train(global_model=global_model, device=DEVICE)
        client_results.append(result)
        print(
            f"Client {result['client_id']} | "
            f"Loss: {result['loss']:.4f} | "
            f"Samples: {result['number_of_samples']}",
            flush=True,
        )

    aggregated_parameters = weighted_fedavg(client_results)
    global_model.load_state_dict(aggregated_parameters)
    val_loss, val_accuracy = evaluate(global_model)
    elapsed_time = time.perf_counter() - start_time
    history.append({
        "round": round_number,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "seconds": elapsed_time,
    })
    print(
        f"Global classical CNN | Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.2f}% | Time: {elapsed_time:.1f}s",
        flush=True,
    )

# Save final model and history
torch.save(global_model.state_dict(), MODEL_PATH)
with open(HISTORY_PATH, "w", newline="") as file:
    writer = csv.DictWriter(
        file, fieldnames=["round", "val_loss", "val_accuracy", "seconds"]
    )
    writer.writeheader()
    writer.writerows(history)

best_round = max(history, key=lambda item: item["val_accuracy"])
print("\n" + "=" * 60)
print("FEDERATED CLASSICAL CNN EXPERIMENT COMPLETED")
print("=" * 60)
print(f"Clients: {NUM_CLIENTS}")
print(f"Rounds: {ROUNDS}")
print(f"Learning rate: {LEARNING_RATE}")
print(f"Initial validation accuracy: {initial_accuracy:.2f}%")
print(f"Final validation accuracy: {history[-1]['val_accuracy']:.2f}%")
print(f"Best validation accuracy: {best_round['val_accuracy']:.2f}% (Round {best_round['round']})")
print(f"Final validation loss: {history[-1]['val_loss']:.4f}")
print(f"Total round time: {sum(item['seconds'] for item in history):.1f}s")
print(f"Global model saved: {MODEL_PATH}")
print(f"Training history saved: {HISTORY_PATH}")

