import torch
import medmnist

from medmnist import INFO
from torchvision import transforms
from torch.utils.data import DataLoader, random_split

from config import (
    DATA_FLAG,
    NUM_CLIENTS,
    BATCH_SIZE,
    RANDOM_SEED,
)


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

    base_size = len(train_dataset) // NUM_CLIENTS

    split_sizes = [base_size] * NUM_CLIENTS
    split_sizes[-1] += (
        len(train_dataset) - sum(split_sizes)
    )

    generator = torch.Generator().manual_seed(
        RANDOM_SEED
    )

    client_datasets = random_split(
        train_dataset,
        split_sizes,
        generator=generator,
    )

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

    print("\nDataset distribution:")

    for client_id, client_dataset in enumerate(
        client_datasets,
        start=1,
    ):
        print(
            f"Client {client_id}: "
            f"{len(client_dataset)} samples"
        )

    print(
        f"Test dataset: {len(test_dataset)} samples\n"
    )

    return client_loaders, test_loader
