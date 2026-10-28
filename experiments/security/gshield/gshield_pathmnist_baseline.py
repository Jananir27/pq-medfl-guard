"""Step 3: build the detector baseline from REAL PathMNIST FL rounds.

Place in the project root next to:
    main.py
    client.py
    server.py
    model_utils.py
    gshield_client_detector.py

This script runs ordinary five-client plaintext PathMNIST FedAvg.  For each
round it records the actual global-model update

    delta_t = W_t - W_(t-1)

and uses the first SAFE_ROUNDS as trusted updates to fit the client-side
GShield-inspired detector.  Later honest rounds are evaluated against that
real baseline.

No existing project file is modified.
"""

import random

import numpy as np
import torch

from client import FLClient
from config import NUM_CLIENTS, RANDOM_SEED
from src.data.dataset import create_data_loaders
from gshield_client_detector import GShieldClientDetector
from src.cnn.model import MedicalCNN
from src.federated.model_utils import flatten_state_dict
from server import weighted_fedavg


# We need several real rounds for a statistical baseline, regardless of the
# current NUM_ROUNDS=1 smoke-test setting in config.py.
SAFE_ROUNDS = 5
EVALUATION_ROUNDS = 2
TOTAL_ROUNDS = SAFE_ROUNDS + EVALUATION_ROUNDS
Z_THRESHOLD = 3.0


def set_random_seeds():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)


def model_vector(model):
    """Flatten the complete model state into one NumPy vector."""
    vector, _ = flatten_state_dict(model.state_dict())
    return vector


def main():
    set_random_seeds()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Real safe rounds: {SAFE_ROUNDS}")
    print(f"Honest evaluation rounds: {EVALUATION_ROUNDS}")

    client_loaders, _ = create_data_loaders()

    clients = [
        FLClient(
            client_id=client_id,
            train_loader=client_loaders[client_id - 1],
        )
        for client_id in range(1, NUM_CLIENTS + 1)
    ]

    global_model = MedicalCNN().to(device)

    detector = GShieldClientDetector(
        z_threshold=Z_THRESHOLD,
        min_safe_rounds=SAFE_ROUNDS,
    )

    print("\n" + "=" * 76)
    print("Step 3 - Real PathMNIST Safe-Round Baseline")
    print("=" * 76)

    for round_number in range(1, TOTAL_ROUNDS + 1):
        print(f"\nFederated round {round_number}/{TOTAL_ROUNDS}")

        # W_(t-1): model received by clients at the start of this round.
        previous_global = model_vector(global_model)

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
                f"samples={result['number_of_samples']}"
            )

        # Honest server FedAvg -> W_t.
        aggregated_parameters = weighted_fedavg(client_results)
        global_model.load_state_dict(aggregated_parameters)

        current_global = model_vector(global_model)

        # This is the quantity the detector should learn:
        # actual global model movement produced by one FL round.
        server_update = current_global - previous_global
        update_norm = float(np.linalg.norm(server_update))

        if round_number <= SAFE_ROUNDS:
            detector.add_safe_update(server_update)
            print(
                f"  SAFE update stored | "
                f"L2 norm={update_norm:.6f}"
            )

            if round_number == SAFE_ROUNDS:
                detector.fit()
                print("\n  Baseline fitted from REAL PathMNIST rounds")
                print(
                    f"  norm mean={detector.norm_mean:.6f}, "
                    f"std={detector.norm_std:.6f}"
                )
                print(
                    f"  cosine mean={detector.cosine_mean:.6f}, "
                    f"std={detector.cosine_std:.6f}"
                )
        else:
            result = detector.evaluate(server_update)
            print(
                f"  HONEST evaluation | "
                f"cos={result.cosine_similarity:.6f} | "
                f"norm={result.update_norm:.6f} | "
                f"cos-z={result.cosine_z_score:.3f} | "
                f"norm-z={result.norm_z_score:.3f} | "
                f"score={result.anomaly_score:.3f} | "
                f"{result.decision}"
            )

    print("\n" + "=" * 76)
    print("Step 3 completed.")
    print(
        "The detector baseline now comes from actual five-client PathMNIST "
        "FedAvg updates, not synthetic vectors."
    )
    print(
        "These final honest rounds are a false-positive sanity check. "
        "Do not tune the threshold merely to force ACCEPT."
    )


if __name__ == "__main__":
    main()

