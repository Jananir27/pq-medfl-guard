#!/usr/bin/env python3
"""
Federated classical-to-quantum weight transfer.

Compare:
    1. Random quantum initialization
    2. Classical-weight-mapped quantum initialization

Architecture:
    Frozen pretrained CNN
    -> Frozen 4D projection
    -> Trainable 4-qubit quantum circuit
    -> Trainable 4-to-24 adapter
    -> Trainable 24-to-9 classifier

Uses:
    - Five-client federated learning
    - Weighted FedAvg
    - PathMNIST
    - Experiment 14 weight-mapping formula

Note:
    The classical teacher was pretrained centrally.
    This experiment performs federated fine-tuning,
    not fully federated pretraining.

    No CKKS or ML-DSA is used in this script.
"""

import argparse
import copy
import csv
import math
import time

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset

from compare_classical_qnn_multiseed import (
    ClassicalCNN,
    datasets,
    seed_all,
)

from model_qnn import HybridQNN
from client_qnn import QNNClient
from server import weighted_fedavg


# --------------------------------------------------
# Transfer QNN architecture
# --------------------------------------------------

class TransferQNN(nn.Module):

    def __init__(self, teacher, quantum_model=None):
        super().__init__()

        # Copy classical pretrained layers.
        self.features = copy.deepcopy(
            teacher.features
        )

        self.pre_quantum = copy.deepcopy(
            teacher.pre_quantum
        )

        # IMPORTANT:
        # Construct a fresh PennyLane quantum layer.
        # Do not deepcopy the quantum simulator.
        self.quantum = HybridQNN().quantum

        if quantum_model is not None:
            self.quantum.load_state_dict(
                quantum_model.quantum.state_dict()
            )

        # Match Experiment 14 architecture.
        self.adapter = nn.Linear(4, 24)
        self.head = nn.Linear(24, 9)

        # Freeze classical pretrained layers.
        for parameter in self.features.parameters():
            parameter.requires_grad_(False)

        for parameter in self.pre_quantum.parameters():
            parameter.requires_grad_(False)

    def clone_for_client(self):
        """
        Create a fresh PennyLane simulator for each client.

        Copy parameters through state_dict rather than
        deepcopying the C++ quantum state-vector object.
        """

        clone = TransferQNN(
            teacher=self,
            quantum_model=None,
        )

        clone.load_state_dict(
            self.state_dict()
        )

        return clone

    def forward(self, images):

        # Frozen classical feature extraction.
        with torch.no_grad():

            x = self.features(images)

            x = torch.flatten(
                x,
                start_dim=1,
            )

            z = torch.tanh(
                self.pre_quantum(x)
            ) * math.pi

        # Trainable quantum circuit.
        quantum_output = self.quantum(z)

        # Trainable classification layers.
        x = self.adapter(quantum_output)

        logits = self.head(x)

        return logits


# --------------------------------------------------
# Compute teacher feature mean
# --------------------------------------------------

def mapping_mean(
    teacher,
    train_subset,
    batch_size,
):
    """
    Calculate mean four-dimensional quantum input.

    Uses training images only.
    """

    teacher.eval()

    total = torch.zeros(
        4,
        dtype=torch.float64,
    )

    count = 0

    loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    with torch.no_grad():

        for images, _ in loader:

            features = teacher.features(images)

            features = features.flatten(1)

            z = torch.tanh(
                teacher.pre_quantum(features)
            ) * math.pi

            total += z.double().sum(0)

            count += len(images)

    if count == 0:
        raise ValueError("Empty training subset")

    return (
        total / count
    ).to(
        dtype=teacher.hidden.weight.dtype
    )


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def evaluate(model, loader):

    model.eval()

    total_samples = 0
    total_correct = 0
    total_loss = 0.0

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():

        for images, labels in loader:

            labels = labels.reshape(-1).long()

            outputs = model(images)

            loss = criterion(
                outputs,
                labels,
            )

            batch_size = len(labels)

            total_loss += (
                loss.item() * batch_size
            )

            total_correct += (
                outputs.argmax(1) == labels
            ).sum().item()

            total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Empty validation loader")

    average_loss = (
        total_loss / total_samples
    )

    accuracy = (
        100.0
        * total_correct
        / total_samples
    )

    return average_loss, accuracy


# --------------------------------------------------
# Federated clients
# --------------------------------------------------

def make_clients(
    train_subset,
    args,
    round_number,
):
    """
    Build five clients with reproducible data ordering.

    Both initialization methods use the same
    client partitions and minibatch seeds.
    """

    indices = np.array_split(
        np.arange(len(train_subset)),
        args.clients,
    )

    clients = []

    for client_id, client_indices in enumerate(
        indices,
        start=1,
    ):

        generator = torch.Generator()

        generator.manual_seed(
            args.seed * 100000
            + round_number * 100
            + client_id
        )

        loader = DataLoader(
            Subset(
                train_subset,
                client_indices.tolist(),
            ),
            batch_size=args.batch_size,
            shuffle=True,
            generator=generator,
            num_workers=0,
        )

        client = QNNClient(
            client_id=client_id,
            train_loader=loader,
            learning_rate=args.lr,
            local_epochs=args.local_epochs,
        )

        clients.append(client)

    return clients


# --------------------------------------------------
# Main experiment
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--data-seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--train-size",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--val-size",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--clients",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--rounds",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--local-epochs",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.003,
    )

    parser.add_argument(
        "--source-prefix",
        default="experiment6_5k",
    )

    parser.add_argument(
        "--prefix",
        default="federated_qnn_transfer_smoke",
    )

    args = parser.parse_args()

    if (
        min(
            args.train_size,
            args.val_size,
            args.clients,
            args.batch_size,
            args.rounds,
            args.local_epochs,
        ) <= 0
        or args.lr <= 0
    ):
        parser.error(
            "All sizes, rounds, epochs and learning rate must be positive"
        )

    if args.clients > args.train_size:
        parser.error(
            "Each client needs at least one training sample"
        )

    torch.set_num_threads(2)

    seed_all(args.seed)

    print("=" * 60, flush=True)
    print(
        "FEDERATED CLASSICAL-TO-QUANTUM WEIGHT TRANSFER",
        flush=True,
    )
    print("=" * 60, flush=True)

    print(
        f"Seed: {args.seed}",
        flush=True,
    )

    print(
        f"Clients: {args.clients}",
        flush=True,
    )

    print(
        f"Rounds: {args.rounds}",
        flush=True,
    )

    print(
        f"Training images: {args.train_size}",
        flush=True,
    )

    print(
        f"Validation images: {args.val_size}",
        flush=True,
    )

    # --------------------------------------------------
    # Load PathMNIST
    # --------------------------------------------------

    train_subset, val_loader, _, _ = datasets(
        args.data_seed,
        args.train_size,
        args.val_size,
        args.batch_size,
    )

    # --------------------------------------------------
    # Load pretrained classical teacher
    # --------------------------------------------------

    checkpoint_path = Path(
        f"{args.source_prefix}"
        f"_seed{args.seed}_source_final.pt"
    )

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Missing teacher checkpoint: {checkpoint_path}"
        )

    teacher = ClassicalCNN()

    teacher.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
    )

    teacher.eval()

    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    print(
        f"Loaded teacher: {checkpoint_path}",
        flush=True,
    )

    # --------------------------------------------------
    # Classical-to-quantum mapping
    # --------------------------------------------------

    mu = mapping_mean(
        teacher,
        train_subset,
        args.batch_size,
    )

    W = teacher.hidden.weight.detach()
    b = teacher.hidden.bias.detach()

    if W.shape != (24, 4):
        raise ValueError(
            f"Unexpected teacher hidden weight shape: {W.shape}"
        )

    if b.shape != (24,):
        raise ValueError(
            f"Unexpected teacher hidden bias shape: {b.shape}"
        )

    # Experiment 14 mapping.
    mapped_angles = (
        math.pi
        * torch.tanh(W @ mu + b)
    )

    # --------------------------------------------------
    # Initialize paired models
    # --------------------------------------------------

    seed_all(args.seed + 10000)

    base_model = TransferQNN(
        teacher=teacher,
        quantum_model=HybridQNN(),
    )

    random_model = base_model.clone_for_client()

    mapped_model = base_model.clone_for_client()

    with torch.no_grad():

        mapped_model.quantum.weights.copy_(
            mapped_angles.reshape_as(
                mapped_model.quantum.weights
            )
        )

    # --------------------------------------------------
    # Initialization verification
    # --------------------------------------------------

    if not torch.allclose(
        mapped_model.quantum.weights.flatten(),
        mapped_angles,
        atol=1e-6,
    ):
        raise RuntimeError(
            "Quantum weight mapping verification failed"
        )

    for model in (random_model, mapped_model):

        if any(
            p.requires_grad
            for p in model.features.parameters()
        ):
            raise RuntimeError(
                "CNN feature extractor is not frozen"
            )

        if any(
            p.requires_grad
            for p in model.pre_quantum.parameters()
        ):
            raise RuntimeError(
                "Classical projection is not frozen"
            )

    random_parameters = dict(
        random_model.named_parameters()
    )

    mapped_parameters = dict(
        mapped_model.named_parameters()
    )

    for name, parameter in random_parameters.items():

        if name != "quantum.weights":

            if not torch.equal(
                parameter,
                mapped_parameters[name],
            ):
                raise RuntimeError(
                    f"Unexpected initialization difference: {name}"
                )

    print(
        "Initialization verified: "
        f"seed={args.seed}, "
        f"mapped angle norm={mapped_angles.norm().item():.5f}",
        flush=True,
    )

    models = {
        "random": random_model,
        "mapped": mapped_model,
    }

    rows = []

    # --------------------------------------------------
    # Round 0 evaluation
    # --------------------------------------------------

    for method, model in models.items():

        loss, accuracy = evaluate(
            model,
            val_loader,
        )

        rows.append({
            "round": 0,
            "method": method,
            "val_loss": loss,
            "val_accuracy": accuracy,
            "seconds": 0.0,
        })

        print(
            f"{method:7s} round 0: "
            f"val={accuracy:.2f}%",
            flush=True,
        )

    # --------------------------------------------------
    # Federated training
    # --------------------------------------------------

    for round_number in range(
        1,
        args.rounds + 1,
    ):

        print(
            f"\nFederated round "
            f"{round_number}/{args.rounds}",
            flush=True,
        )

        for method, model in models.items():

            start_time = time.perf_counter()

            clients = make_clients(
                train_subset,
                args,
                round_number,
            )

            client_results = []

            for client in clients:

                result = client.train(
                    global_model=model,
                    device=torch.device("cpu"),
                )

                client_results.append(result)

                print(
                    f"{method:7s} "
                    f"client {result['client_id']} "
                    f"loss={result['loss']:.4f}",
                    flush=True,
                )

            # Weighted federated averaging.
            aggregated_parameters = weighted_fedavg(
                client_results
            )

            model.load_state_dict(
                aggregated_parameters
            )

            # Global validation.
            loss, accuracy = evaluate(
                model,
                val_loader,
            )

            elapsed = (
                time.perf_counter()
                - start_time
            )

            rows.append({
                "round": round_number,
                "method": method,
                "val_loss": loss,
                "val_accuracy": accuracy,
                "seconds": elapsed,
            })

            print(
                f"{method:7s} "
                f"round {round_number}/{args.rounds}: "
                f"val={accuracy:.2f}% "
                f"time={elapsed:.1f}s",
                flush=True,
            )

    # --------------------------------------------------
    # Save results
    # --------------------------------------------------

    history_path = Path(
        f"{args.prefix}_history.csv"
    )

    with history_path.open(
        "w",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "round",
                "method",
                "val_loss",
                "val_accuracy",
                "seconds",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    for method, model in models.items():

        model_path = (
            f"{args.prefix}_{method}_final.pt"
        )

        torch.save(
            model.state_dict(),
            model_path,
        )

        print(
            f"Saved model: {model_path}",
            flush=True,
        )

    print(
        f"\nFinished. Results: {history_path}",
        flush=True,
    )

    print(
        "No CKKS or ML-DSA in this comparison.",
        flush=True,
    )


if __name__ == "__main__":
    main()
