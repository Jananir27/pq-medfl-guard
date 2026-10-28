
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import torch
import medmnist

from medmnist import INFO
from torchvision import transforms
from torch.utils.data import DataLoader, Subset
from model_qnn import HybridQNN

torch.set_num_threads(2)

SEED = 42
BATCH_SIZE = 8
VAL_SAMPLES = 128

info = INFO["pathmnist"]
DataClass = getattr(medmnist, info["python_class"])

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5] * 3,
        std=[0.5] * 3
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

# Reproduce the same 32 training images.
train_rng = np.random.default_rng(SEED)
train_indices = train_rng.choice(
    len(train_dataset), 32, replace=False
)

# Select a separate, fixed validation subset.
val_rng = np.random.default_rng(SEED)
val_indices = val_rng.choice(
    len(val_dataset), VAL_SAMPLES, replace=False
)

train_loader = DataLoader(
    Subset(train_dataset, train_indices),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

val_loader = DataLoader(
    Subset(val_dataset, val_indices),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

model = HybridQNN().cpu()

model.load_state_dict(
    torch.load(
        "hybrid_qnn_overfit32_130epochs.pt",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

criterion = torch.nn.CrossEntropyLoss()

def evaluate(loader):
    correct = 0
    total = 0
    total_loss = 0.0

    with torch.no_grad():
        for images, labels in loader:
            labels = labels.view(-1).long()

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)
            correct += (
                outputs.argmax(dim=1) == labels
            ).sum().item()

            total += labels.size(0)

    return total_loss / total, 100 * correct / total

train_loss, train_acc = evaluate(train_loader)
val_loss, val_acc = evaluate(val_loader)

print("=" * 50)
print("HYBRID QNN EVALUATION")
print("=" * 50)

print(f"Training accuracy: {train_acc:.2f}%")
print(f"Training loss: {train_loss:.4f}")
print(f"Validation accuracy: {val_acc:.2f}%")
print(f"Validation loss: {val_loss:.4f}")

print("\nEvaluation completed successfully!")

