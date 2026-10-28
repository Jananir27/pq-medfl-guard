import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from client import FLClient
from config import NUM_CLIENTS, NUM_ROUNDS, RANDOM_SEED
from src.data.dataset import create_data_loaders
from src.utils.metrics import evaluate_model
from src.cnn.model import MedicalCNN
from server import weighted_fedavg


def set_random_seeds():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            RANDOM_SEED
        )


def save_results(history, global_model):
    results_directory = Path("results")
    results_directory.mkdir(exist_ok=True)

    results_dataframe = pd.DataFrame(history)

    results_dataframe.to_csv(
        results_directory
        / "plaintext_fl_results.csv",
        index=False,
    )

    torch.save(
        global_model.state_dict(),
        results_directory
        / "plaintext_global_model.pt",
    )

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
    plt.title("Five-client plaintext federated learning")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        results_directory
        / "plaintext_fl_convergence.png",
        dpi=300,
    )

    plt.close()


def main():
    set_random_seeds()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Using device: {device}")

    client_loaders, test_loader = (
        create_data_loaders()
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

    global_model = MedicalCNN().to(device)

    history = []

    for round_number in range(
        1,
        NUM_ROUNDS + 1,
    ):
        print(
            f"\nFederated round "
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
                f"Client {result['client_id']}: "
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

        round_result = {
            "round": round_number,
            **metrics,
        }

        history.append(round_result)

        print(
            f"Global model: "
            f"accuracy="
            f"{metrics['accuracy']:.4f}, "
            f"macro-F1="
            f"{metrics['macro_f1']:.4f}, "
            f"AUROC="
            f"{metrics['auroc']:.4f}"
        )

    save_results(history, global_model)

    print("\nTraining completed.")
    print("Results saved in the results directory.")


if __name__ == "__main__":
    main()
