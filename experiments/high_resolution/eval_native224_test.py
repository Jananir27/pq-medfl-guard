import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from medmnist import PathMNIST

from experiments.high_resolution.hqnn224_native_pooled import HQNN224NativePooled


SEEDS = [42, 43, 44, 45, 46]
CHECKPOINT_ROOT = Path("checkpoints/high_resolution/native224_earlystop")
RESULT_ROOT = Path("results/high_resolution/native224_test")


def load_model(seed):
    path = CHECKPOINT_ROOT / f"seed{seed}" / "best_val_loss.pt"

    if not path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {path}")

    # Load only checkpoints created by our own training script.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    if isinstance(checkpoint, dict):
        state = checkpoint
        for key in ("model_state_dict", "state_dict", "model_state", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                state = checkpoint[key]
                break
    else:
        raise ValueError(f"Unexpected checkpoint format: {path}")

    model = HQNN224NativePooled()
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    torch.set_num_threads(2)

    # Must match the training-time preprocessing.
    # No resizing is performed.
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
            f"Unexpected native image resolution: {dataset.imgs.shape}"
        )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    print(f"Test split: {len(dataset)} images", flush=True)
    print(f"Original image shape: {dataset.imgs.shape}", flush=True)

    if RESULT_ROOT.exists() and any(RESULT_ROOT.iterdir()):
        raise FileExistsError(
            f"{RESULT_ROOT} already has output files. "
            "Preserving existing evaluation results."
        )

    RESULT_ROOT.mkdir(parents=True, exist_ok=True)

    rows = []

    for seed in SEEDS:
        print(f"\nEvaluating seed {seed}", flush=True)

        model = load_model(seed)
        predictions = []
        targets = []
        total_loss = 0.0
        total_examples = 0

        with torch.inference_mode():
            for images, labels in loader:
                labels = labels.reshape(-1).long()

                logits = model(images)
                loss = F.cross_entropy(
                    logits,
                    labels,
                    reduction="sum",
                )

                total_loss += loss.item()
                total_examples += len(labels)

                predictions.extend(logits.argmax(dim=1).tolist())
                targets.extend(labels.tolist())

        acc = accuracy_score(targets, predictions)
        macro_f1 = f1_score(
            targets,
            predictions,
            labels=list(range(9)),
            average="macro",
            zero_division=0,
        )

        result = {
            "seed": seed,
            "test_images": total_examples,
            "test_loss": total_loss / total_examples,
            "test_accuracy": acc,
            "test_macro_f1": macro_f1,
        }

        rows.append(result)

        matrix = confusion_matrix(
            targets,
            predictions,
            labels=list(range(9)),
        )

        np.savetxt(
            RESULT_ROOT / f"seed{seed}_confusion_matrix.csv",
            matrix,
            delimiter=",",
            fmt="%d",
        )

        print(json.dumps(result, indent=2), flush=True)

    with open(RESULT_ROOT / "test_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    f1s = np.array([r["test_macro_f1"] for r in rows])
    accuracies = np.array([r["test_accuracy"] for r in rows])

    summary = {
        "architecture": "HQNN224NativePooled",
        "checkpoint_selection": "best_validation_loss",
        "seed_count": len(SEEDS),
        "test_images_per_seed": len(dataset),
        "test_macro_f1_mean": float(f1s.mean()),
        "test_macro_f1_std": float(f1s.std(ddof=1)),
        "test_accuracy_mean": float(accuracies.mean()),
        "test_accuracy_std": float(accuracies.std(ddof=1)),
    }

    with open(RESULT_ROOT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nFINAL FIVE-SEED TEST RESULTS", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
