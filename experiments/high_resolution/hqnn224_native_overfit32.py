import random
import time

import medmnist
import numpy as np
import torch
import torch.nn as nn

from medmnist import INFO
from torchvision import transforms
from torch.utils.data import DataLoader, Subset

from experiments.high_resolution.hqnn224_native_model import (
    HQNN224Native
)

SEED = 42
EPOCHS = 200

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,) * 3, (0.5,) * 3)
])

cls = getattr(
    medmnist,
    INFO["pathmnist"]["python_class"]
)

dataset = cls(
    split="train",
    size=224,
    transform=transform,
    download=True
)

indices = np.random.default_rng(SEED).choice(
    len(dataset), 32, replace=False
).tolist()

loader = DataLoader(
    Subset(dataset, indices),
    batch_size=8,
    shuffle=True,
    num_workers=0
)

model = HQNN224Native()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.003
)
criterion = nn.CrossEntropyLoss()

start = time.perf_counter()

for epoch in range(1, EPOCHS + 1):
    model.train()

    for images, labels in loader:
        labels = labels.view(-1).long()

        optimizer.zero_grad()
        output = model(images)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()

    if epoch == 1 or epoch % 10 == 0:
        model.eval()

        correct = 0
        total = 0
        predictions = []

        with torch.no_grad():
            for images, labels in loader:
                output = model(images)
                predicted = output.argmax(dim=1)

                labels = labels.view(-1).long()

                correct += (
                    predicted == labels
                ).sum().item()

                total += len(labels)
                predictions.extend(predicted.tolist())

        accuracy = 100 * correct / total

        print(
            f"Epoch {epoch:3d}/{EPOCHS} | "
            f"Train Acc {accuracy:.2f}% | "
            f"Loss {loss.item():.4f} | "
            f"Predicted classes "
            f"{sorted(set(predictions))}",
            flush=True
        )

        if accuracy == 100:
            print(
                "SUCCESS: Memorized all 32 images",
                flush=True
            )
            break

print(
    "Elapsed seconds:",
    round(time.perf_counter() - start, 2)
)
