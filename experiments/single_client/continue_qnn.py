
import os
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

SEED = 42
EXTRA_EPOCHS = 100
BATCH_SIZE = 8

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)

info = INFO["pathmnist"]
DataClass = getattr(medmnist, info["python_class"])

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5] * 3,
        std=[0.5] * 3
    )
])

dataset = DataClass(
    split="train",
    transform=transform,
    download=True
)

# Reproduce the exact same 32-image subset
rng = np.random.default_rng(SEED)
indices = rng.choice(
    len(dataset), 32, replace=False
)

loader = DataLoader(
    Subset(dataset, indices),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

model = HybridQNN().cpu()

model.load_state_dict(
    torch.load(
        "hybrid_qnn_overfit32.pt",
        map_location="cpu",
        weights_only=True
    )
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.003
)

criterion = torch.nn.CrossEntropyLoss()

print("Continuing QNN training from epoch 30...")

for epoch in range(1, EXTRA_EPOCHS + 1):
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        labels = labels.view(-1).long()

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (
            outputs.argmax(1) == labels
        ).sum().item()
        total += labels.size(0)

    if epoch == 1 or epoch % 10 == 0:
        print(
            f"Total Epoch {30 + epoch:03d} | "
            f"Loss: {total_loss / total:.4f} | "
            f"Accuracy: {100 * correct / total:.2f}%",
            flush=True
        )

torch.save(
    model.state_dict(),
    "hybrid_qnn_overfit32_130epochs.pt"
)

print("Continued model saved successfully.")

