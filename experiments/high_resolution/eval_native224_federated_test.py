#!/usr/bin/env python3
"""Independent PathMNIST test evaluation of saved federated HQNNs.

Evaluates 5 plaintext and 5 CKKS-secured FedAvg checkpoints.
Does not train or modify model checkpoints.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from medmnist import PathMNIST
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import transforms

from experiments.high_resolution.hqnn224_native_pooled import (
    HQNN224NativePooled,
)


SEEDS = [42, 43, 44, 45, 46]
ROUNDS = 40

CHECKPOINTS = {
    "plaintext": Path(
        "checkpoints/high_resolution/native224_fedavg_plaintext"
    ),
    "secure": Path(
        "checkpoints/high_resolution/native224_secure_fedavg"
    ),
}

RESULT_ROOT = Path(
    "results/high_resolution/native224_federated_test"
)


def checkpoint_path(method, seed):
    filename = (
        "plaintext_best.pt"
        if method == "plaintext"
        else "secure_best.pt"
    )

    return (
        CHECKPOINTS[method]
        / f"seed{seed}_rounds{ROUNDS}"
        / filename
    )


def load_model(method, seed):
    path = checkpoint_path(method, seed)

    # Only load checkpoints created by this research project.
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"Invalid checkpoint: {path}")

    if "model_state" not in checkpoint:
        raise RuntimeError(f"Missing model_state: {path}")

    if checkpoint.get("seed") != seed:
        raise RuntimeError(f"Seed mismatch: {path}")

    model = HQNN224NativePooled()
    model.load_state_dict(
        checkpoint["model_state"],
        strict=True,
    )
    model.eval()

    return model, checkpoint


def evaluate(model, loader):
    predictions = []
    targets = []
    total_loss = 0.0
    total_examples = 0

    with torch.inference_mode():
        for images, labels in loader:
            labels = labels.reshape(-1).long()

            logits = model(images)

            total_loss += F.cross_entropy(
                logits,
                labels,
                reduction="sum",
            ).item()

            total_examples += len(labels)

            predictions.extend(
                logits.argmax(dim=1).tolist()
            )
            targets.extend(labels.tolist())

    accuracy = float(
        accuracy_score(targets, predictions)
    )

    macro_f1 = float(
        f1_score(
            targets,
            predictions,
            labels=list(range(9)),
            average="macro",
            zero_division=0,
        )
    )

    matrix = confusion_matrix(
        targets,
        predictions,
        labels=list(range(9)),
    )

    return {
        "test_images": total_examples,
        "test_loss": total_loss / total_examples,
        "test_accuracy": accuracy,
        "test_macro_f1": macro_f1,
    }, matrix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=None)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )
    args = parser.parse_args()

    torch.set_num_threads(2)

    # Verify all inputs before starting the evaluation.
    for method in CHECKPOINTS:
        for seed in SEEDS:
            path = checkpoint_path(method, seed)
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing checkpoint: {path}"
                )

    # Do not overwrite or mix previous test evaluations.
    if RESULT_ROOT.exists():
        raise SystemExit(
            f"STOP: {RESULT_ROOT} already exists. "
            "Existing results are preserved."
        )

    # Identical preprocessing to centralized evaluation.
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
        ),
    ])

    dataset_args = {
        "split": "test",
        "size": 224,
        "transform": transform,
        "download": False,
    }

    if args.data_root:
        dataset_args["root"] = args.data_root

    dataset = PathMNIST(**dataset_args)

    if tuple(dataset.imgs.shape[1:3]) != (224, 224):
        raise RuntimeError(
            f"Unexpected image shape: {dataset.imgs.shape}"
        )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    print("INDEPENDENT FEDERATED HQNN-224 TEST")
    print("Test images:", len(dataset))
    print("Original shape:", dataset.imgs.shape)
    print("Methods: plaintext, secure")
    print("Seeds:", SEEDS)
    print("Checkpoint selection: best validation macro-F1")
    print("No resizing, retraining or test-set selection")
    print(flush=True)

    RESULT_ROOT.mkdir(parents=True)

    rows = []

    for method in ("plaintext", "secure"):
        for seed in SEEDS:
            print(
                f"Evaluating {method}, seed {seed}",
                flush=True,
            )

            model, checkpoint = load_model(
                method, seed
            )

            metrics, matrix = evaluate(
                model, loader
            )

            result = {
                "method": method,
                "seed": seed,
                "checkpoint_round": checkpoint["round"],
                "validation_macro_f1": checkpoint["val_macro_f1"],
                **metrics,
            }

            rows.append(result)

            np.savetxt(
                RESULT_ROOT
                / f"{method}_seed{seed}_confusion_matrix.csv",
                matrix,
                delimiter=",",
                fmt="%d",
            )

            # Save each completed model independently.
            with (
                RESULT_ROOT
                / f"{method}_seed{seed}_result.json"
            ).open("w") as f:
                json.dump(result, f, indent=2)

            print(
                f"  Test accuracy: "
                f"{metrics['test_accuracy'] * 100:.2f}%"
            )
            print(
                f"  Test macro-F1: "
                f"{metrics['test_macro_f1']:.4f}"
            )
            print(
                f"  Selected round: "
                f"{checkpoint['round']}",
                flush=True,
            )

    with (RESULT_ROOT / "test_results.csv").open(
        "w", newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "architecture": "HQNN224NativePooled",
        "test_split": "official PathMNIST",
        "resolution": 224,
        "test_images_per_checkpoint": len(dataset),
        "selection_rule": "best_validation_macro_f1",
        "round_budget": ROUNDS,
        "seed_count": len(SEEDS),
        "methods": {},
    }

    for method in ("plaintext", "secure"):
        subset = [
            row for row in rows
            if row["method"] == method
        ]

        f1s = np.array([
            row["test_macro_f1"]
            for row in subset
        ])

        accs = np.array([
            row["test_accuracy"]
            for row in subset
        ])

        summary["methods"][method] = {
            "mean_test_macro_f1": float(f1s.mean()),
            "std_test_macro_f1": float(
                f1s.std(ddof=1)
            ),
            "mean_test_accuracy": float(
                accs.mean()
            ),
            "std_test_accuracy": float(
                accs.std(ddof=1)
            ),
        }

    with (RESULT_ROOT / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print("\nFINAL FEDERATED TEST RESULTS")
    print(json.dumps(summary, indent=2))
    print("\nALL 10 FEDERATED MODELS EVALUATED", flush=True)


if __name__ == "__main__":
    main()
