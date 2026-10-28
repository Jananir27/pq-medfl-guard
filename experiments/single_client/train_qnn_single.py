
import os

# Limit CPU usage on the shared UiS server.
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import random
import numpy as np
import torch
import medmnist

from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from medmnist import INFO
from model_qnn import HybridQNN


# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42
DATA_FLAG = "pathmnist"

TRAIN_SAMPLES = 32
EPOCHS = 30
BATCH_SIZE = 8
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)

print("=" * 55)
print("HYBRID QUANTUM NEURAL NETWORK")
print("32-IMAGE OVERFITTING EXPERIMENT")
print("=" * 55)

print(f"Device: {DEVICE}")
print(f"Training samples: {TRAIN_SAMPLES}")
print(f"Epochs: {EPOCHS}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Learning rate: {LEARNING_RATE}")


# ==========================================
# 2. LOAD PATHMNIST
# ==========================================

info = INFO[DATA_FLAG]
DataClass = getattr(
    medmnist,
    info["python_class"]
)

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

print(f"\nFull training dataset: {len(train_dataset)}")


# ==========================================
# 3. SELECT 32 FIXED IMAGES
# ==========================================

rng = np.random.default_rng(SEED)

train_indices = rng.choice(
    len(train_dataset),
    TRAIN_SAMPLES,
    replace=False
)

small_train_dataset = Subset(
    train_dataset,
    train_indices
)

train_loader = DataLoader(
    small_train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

print(f"Selected training images: {len(small_train_dataset)}")

selected_labels = [
    int(train_dataset[int(i)][1].item())
    for i in train_indices
]

print(
    "Class distribution:",
    np.bincount(selected_labels, minlength=9)
)


# ==========================================
# 4. INITIALIZE HYBRID QNN
# ==========================================

model = HybridQNN().to(DEVICE)

criterion = torch.nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

total_params = sum(
    p.numel() for p in model.parameters()
)

print(f"\nTotal trainable parameters: {total_params}")

print("\nStarting training...\n")


# ==========================================
# 5. TRAINING LOOP
# ==========================================

history = []

for epoch in range(EPOCHS):

    model.train()

    train_loss = 0.0
    train_correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.view(-1).long().to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        batch_size = labels.size(0)

        train_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)

        train_correct += (
            predictions == labels
        ).sum().item()

        total += batch_size

    avg_loss = train_loss / total
    accuracy = 100.0 * train_correct / total

    history.append({
        "epoch": epoch + 1,
        "loss": avg_loss,
        "accuracy": accuracy
    })

    if (
        epoch == 0
        or (epoch + 1) % 5 == 0
        or epoch == EPOCHS - 1
    ):
        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {avg_loss:.4f} | "
            f"Train Accuracy: {accuracy:.2f}%",
            flush=True
        )


# ==========================================
# 6. FINAL EVALUATION
# ==========================================

model.eval()

correct = 0
total = 0

evaluation_loader = DataLoader(
    small_train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

with torch.no_grad():

    for images, labels in evaluation_loader:

        images = images.to(DEVICE)
        labels = labels.view(-1).long().to(DEVICE)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

final_accuracy = 100.0 * correct / total

print("\n" + "=" * 55)
print("FINAL RESULTS")
print("=" * 55)

print(f"Training samples: {TRAIN_SAMPLES}")
print(f"Final training accuracy: {final_accuracy:.2f}%")
print(f"Final epoch loss: {history[-1]['loss']:.4f}")


# ==========================================
# 7. SAVE MODEL AND RESULTS
# ==========================================

torch.save(
    model.state_dict(),
    "hybrid_qnn_overfit32.pt"
)

import csv

with open(
    "qnn_overfit32_history.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=["epoch", "loss", "accuracy"]
    )

    writer.writeheader()
    writer.writerows(history)

print("\nModel saved: hybrid_qnn_overfit32.pt")
print("History saved: qnn_overfit32_history.csv")
print("Experiment completed successfully!")

