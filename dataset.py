import numpy as np
import torch
import medmnist

from medmnist import INFO
from torchvision import transforms
from torch.utils.data import DataLoader, Subset, random_split

from config import (
    DATA_FLAG,
    NUM_CLIENTS,
    BATCH_SIZE,
    RANDOM_SEED,
    DATA_PARTITION,
    DIRICHLET_ALPHA,
    NUM_CLASSES,
)


def _extract_labels(dataset):
    return np.asarray(dataset.labels).reshape(-1).astype(int)


def _dirichlet_split(dataset, alpha, seed):
    """Create reproducible label-skewed client subsets."""
    if alpha <= 0:
        raise ValueError("DIRICHLET_ALPHA must be greater than zero")
    rng = np.random.default_rng(seed)
    labels = _extract_labels(dataset)
    client_indices = [[] for _ in range(NUM_CLIENTS)]
    for class_id in np.unique(labels):
        class_indices = np.flatnonzero(labels == class_id)
        rng.shuffle(class_indices)
        proportions = rng.dirichlet(np.full(NUM_CLIENTS, alpha))
        boundaries = (np.cumsum(proportions)[:-1] * len(class_indices)).astype(int)
        for client_id, indices in enumerate(np.split(class_indices, boundaries)):
            client_indices[client_id].extend(indices.tolist())
    for empty_id in [i for i, values in enumerate(client_indices) if not values]:
        donor_id = max(range(NUM_CLIENTS), key=lambda i: len(client_indices[i]))
        client_indices[empty_id].append(client_indices[donor_id].pop())
    for indices in client_indices:
        rng.shuffle(indices)
    return [Subset(dataset, indices) for indices in client_indices]


def _print_distribution(client_datasets, train_dataset):
    labels = _extract_labels(train_dataset)
    print(f"\nDataset partition: {DATA_PARTITION}")
    for client_id, client_dataset in enumerate(client_datasets, start=1):
        indices = np.asarray(client_dataset.indices, dtype=int)
        counts = np.bincount(labels[indices], minlength=NUM_CLASSES)
        print(f"Client {client_id}: {len(indices)} samples; class counts={counts.tolist()}")


def create_data_loaders():
    info = INFO[DATA_FLAG]
    data_class = getattr(
        medmnist,
        info["python_class"],
    )

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5],
        ),
    ])

    train_dataset = data_class(
        split="train",
        transform=transform,
        download=True,
    )

    test_dataset = data_class(
        split="test",
        transform=transform,
        download=True,
    )

    if DATA_PARTITION == "iid":
        base_size = len(train_dataset) // NUM_CLIENTS
        split_sizes = [base_size] * NUM_CLIENTS
        split_sizes[-1] += len(train_dataset) - sum(split_sizes)
        generator = torch.Generator().manual_seed(RANDOM_SEED)
        client_datasets = random_split(train_dataset, split_sizes, generator=generator)
    elif DATA_PARTITION == "dirichlet":
        client_datasets = _dirichlet_split(train_dataset, DIRICHLET_ALPHA, RANDOM_SEED)
    else:
        raise ValueError("DATA_PARTITION must be 'iid' or 'dirichlet'")

    client_loaders = [
        DataLoader(
            client_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
        )
        for client_dataset in client_datasets
    ]

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    _print_distribution(client_datasets, train_dataset)

    print(
        f"Test dataset: {len(test_dataset)} samples\n"
    )

    return client_loaders, test_loader

