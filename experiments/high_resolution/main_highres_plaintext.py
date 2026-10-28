"""Step 8A: five-client plaintext FL baseline on PathMNIST-224."""

import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from client import FLClient
from config import NUM_CLIENTS, NUM_ROUNDS, RANDOM_SEED, DATA_PARTITION, DIRICHLET_ALPHA
from src.data.dataset_highres import create_highres_data_loaders
from src.utils.metrics import evaluate_model
from src.cnn.model_highres import HighResMedicalCNN
from server import weighted_fedavg


def set_random_seeds():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)


def count_parameters(model):
    return sum(
        parameter.numel()
        for parameter in model.parameters()
    )


    # ---------------------------------------------------------
    # Build experiment-specific result name
    # ---------------------------------------------------------
    if DATA_PARTITION == "dirichlet":
        experiment_name = (
            f"pathmnist224_dirichlet_alpha{DIRICHLET_ALPHA}"
        )
    else:
        experiment_name = "pathmnist224_iid"

    # ---------------------------------------------------------
    # Save round-by-round metrics
    # ---------------------------------------------------------
    results_dataframe.to_csv(
        results_directory
        / f"{experiment_name}_metrics.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # Save final global model
    # ---------------------------------------------------------
    torch.save(
        global_model.state_dict(),
        results_directory
        / f"{experiment_name}_global_model.pt",
    )

    # ---------------------------------------------------------
    # Plot convergence
    # ---------------------------------------------------------
    plt.figure(figsize=(8, 5))

    plt.plot(
        results_dataframe["round"],
        results_dataframe["accuracy"],
        marker="o",
        label="Accuracy",
    )

    plt.plot(
        results_dataframe["round"],
        results_dataframe["macro_f1"],
        marker="s",
        label="Macro-F1",
    )

    plt.xlabel("Federated-learning round")
    plt.ylabel("Score")

    if DATA_PARTITION == "dirichlet":
        plt.title(
            "PathMNIST-224 five-client plaintext FL "
            f"(Dirichlet, alpha={DIRICHLET_ALPHA})"
        )
    else:
        plt.title(
            "PathMNIST-224 five-client plaintext FL (IID)"
        )

    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    # ---------------------------------------------------------
    # Save convergence figure
    # ---------------------------------------------------------
    plt.savefig(
        results_directory
        / f"{experiment_name}_convergence.png",
        dpi=300,
    )

    plt.close()

    print()
    print("Results saved:")
    print(
        results_directory
        / f"{experiment_name}_metrics.csv"
    )
    print(
        results_directory
        / f"{experiment_name}_global_model.pt"
    )
    print(
        results_directory
        / f"{experiment_name}_convergence.png"
    )

def main():
    set_random_seeds()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 88)
    print("Step 8A - PathMNIST-224 Plaintext Federated Learning")
    print("=" * 88)
    print(f"Using device: {device}")

    client_loaders, test_loader = (
        create_highres_data_loaders()
    )

    clients = [
        FLClient(
            client_id=client_id,
            train_loader=client_loaders[
                client_id - 1
            ],
        )
        for client_id in range(
            1,
            NUM_CLIENTS + 1,
        )
    ]

    global_model = HighResMedicalCNN().to(device)

    parameter_count = count_parameters(global_model)

    print(
        f"High-resolution CNN parameters: "
        f"{parameter_count:,}"
    )
    print(
        "Note: plaintext baseline only; "
        "CKKS/ML-DSA are intentionally disabled.\n"
    )

    history = []

    for round_number in range(
        1,
        NUM_ROUNDS + 1,
    ):
        print(
            f"Federated round "
            f"{round_number}/{NUM_ROUNDS}"
        )

        client_results = []

        for client in clients:
            result = client.train(
                global_model=global_model,
                device=device,
            )

            client_results.append(result)

            print(
                f"  Client {result['client_id']}: "
                f"loss={result['loss']:.4f}, "
                f"samples="
                f"{result['number_of_samples']}"
            )

        aggregated_parameters = weighted_fedavg(
            client_results
        )

        global_model.load_state_dict(
            aggregated_parameters
        )

        metrics = evaluate_model(
            global_model,
            test_loader,
            device,
        )

        history.append({
            "round": round_number,
            **metrics,
        })

        print(
            f"  Global model: "
            f"accuracy={metrics['accuracy']:.4f}, "
            f"macro-F1={metrics['macro_f1']:.4f}, "
            f"AUROC={metrics['auroc']:.4f}\n"
        )

    save_results(history, global_model)

    print("Step 8A completed.")
    print(
        "Results saved under results/pathmnist224_*"
    )


if __name__ == "__main__":
    main()

