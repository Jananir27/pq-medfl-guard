"""Step 3B experiment: repeat honest PathMNIST FL with adaptive baseline.

Place in project root next to:
    gshield_adaptive_detector.py
    client.py
    config.py
    dataset.py
    model.py
    model_utils.py
    server.py

No existing project file is modified.
"""

import random

import numpy as np
import torch

from client import FLClient
from config import NUM_CLIENTS, RANDOM_SEED
from src.data.dataset import create_data_loaders
from gshield_adaptive_detector import AdaptiveGShieldClientDetector
from src.cnn.model import MedicalCNN
from src.federated.model_utils import flatten_state_dict
from server import weighted_fedavg


SAFE_ROUNDS = 5
EVALUATION_ROUNDS = 5
TOTAL_ROUNDS = SAFE_ROUNDS + EVALUATION_ROUNDS

WINDOW_SIZE = 5
Z_THRESHOLD = 3.0
REQUIRED_WARNINGS = 2


def set_random_seeds():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)


def model_vector(model):
    vector, _ = flatten_state_dict(model.state_dict())
    return vector


def main():
    set_random_seeds()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Safe rounds: {SAFE_ROUNDS}")
    print(f"Honest evaluation rounds: {EVALUATION_ROUNDS}")
    print(f"Rolling window: {WINDOW_SIZE}")
    print(f"Z threshold: {Z_THRESHOLD}")
    print(f"Warnings required for rejection: {REQUIRED_WARNINGS}")

    client_loaders, _ = create_data_loaders()
    clients = [
        FLClient(
            client_id=client_id,
            train_loader=client_loaders[client_id - 1],
        )
        for client_id in range(1, NUM_CLIENTS + 1)
    ]

    global_model = MedicalCNN().to(device)

    detector = AdaptiveGShieldClientDetector(
        window_size=WINDOW_SIZE,
        z_threshold=Z_THRESHOLD,
        min_safe_rounds=SAFE_ROUNDS,
        required_warnings=REQUIRED_WARNINGS,
    )

    accepted = 0
    rejected = 0

    print("\n" + "=" * 84)
    print("Step 3B - Adaptive Honest PathMNIST Baseline Test")
    print("=" * 84)

    for round_number in range(1, TOTAL_ROUNDS + 1):
        print(f"\nFederated round {round_number}/{TOTAL_ROUNDS}")

        previous_global = model_vector(global_model)

        client_results = []
        for client in clients:
            result = client.train(global_model=global_model, device=device)
            client_results.append(result)
            print(
                f"  Client {result['client_id']}: "
                f"loss={result['loss']:.4f}, "
                f"samples={result['number_of_samples']}"
            )

        aggregated_parameters = weighted_fedavg(client_results)
        global_model.load_state_dict(aggregated_parameters)

        current_global = model_vector(global_model)
        server_update = current_global - previous_global
        update_norm = float(np.linalg.norm(server_update))

        if round_number <= SAFE_ROUNDS:
            detector.add_safe_update(server_update)
            print(
                f"  TRUSTED bootstrap update stored | "
                f"L2 norm={update_norm:.6f}"
            )
        else:
            result = detector.evaluate(
                server_update,
                learn_if_accepted=True,
            )

            if result.decision == "ACCEPT":
                accepted += 1
            else:
                rejected += 1

            print(
                f"  HONEST evaluation | "
                f"cos={result.cosine_similarity:.6f} | "
                f"norm={result.update_norm:.6f} | "
                f"cos-z={result.cosine_z_score:.3f} | "
                f"norm-z={result.norm_z_score:.3f} | "
                f"warnings={result.warning_count}/2 | "
                f"{result.decision}"
            )

    total_eval = accepted + rejected
    false_positive_rate = rejected / total_eval if total_eval else 0.0

    print("\n" + "=" * 84)
    print("Step 3B summary")
    print("=" * 84)
    print(f"Honest rounds accepted : {accepted}")
    print(f"Honest rounds rejected : {rejected}")
    print(f"False-positive rate    : {false_positive_rate:.2%}")
    print(
        "\nAccepted updates were added to the rolling trusted window; "
        "rejected updates were not."
    )
    print(
        "Do not change the threshold merely to obtain a 0% false-positive rate. "
        "Use these results to decide whether the detector design is suitable "
        "before injecting attacks."
    )


if __name__ == "__main__":
    main()

