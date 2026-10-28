"""Step 4: real PathMNIST malicious-server detection experiment.

Place in the project root next to:
    gshield_adaptive_detector.py
    client.py, config.py, dataset.py, model.py, model_utils.py, server.py

Experiment design
-----------------
1. Run 5 honest PathMNIST FL rounds to build the trusted rolling baseline.
2. In round 6, train the five clients ONCE.
3. From those exact same client results, construct:
      - honest weighted FedAvg
      - client omission
      - client duplication
      - incorrect equal weights
      - stale global model
4. Evaluate every candidate from the same pre-attack global model and the
   same frozen detector baseline.
5. Do NOT learn from any candidate during this comparison.

No existing project file is modified.
"""

import copy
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
WINDOW_SIZE = 5
Z_THRESHOLD = 3.0
REQUIRED_WARNINGS = 2


def set_random_seeds():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)


def state_to_vector(state_dict):
    vector, _ = flatten_state_dict(state_dict)
    return np.asarray(vector, dtype=np.float64)


def model_vector(model):
    return state_to_vector(model.state_dict())


def clone_result(result):
    """Deep-copy one client training result, including tensors."""
    cloned = dict(result)
    cloned["parameters"] = {
        name: tensor.detach().clone()
        for name, tensor in result["model_parameters"].items()
    }
    return cloned


def equal_weight_average(client_results):
    """Malicious aggregation: ignore sample counts and average clients equally."""
    if not client_results:
        raise ValueError("client_results cannot be empty")

    averaged = {}
    n = len(client_results)

    for name in client_results[0]["model_parameters"]:
        tensors = [
            result["model_parameters"][name]
            for result in client_results
        ]

        if torch.is_floating_point(tensors[0]):
            averaged[name] = sum(tensor / n for tensor in tensors)
        else:
            # Non-floating buffers cannot be meaningfully averaged here.
            averaged[name] = tensors[0].clone()

    return averaged


def build_attack_candidates(client_results, previous_state):
    """Construct all candidates from the SAME client updates."""
    honest = weighted_fedavg(client_results)

    # Omission: malicious server silently excludes the last client.
    omission = weighted_fedavg(client_results[:-1])

    # Duplication: malicious server counts Client 1 twice.
    duplicated_results = [
        clone_result(result) for result in client_results
    ]
    duplicated_results.append(clone_result(client_results[0]))
    duplication = weighted_fedavg(duplicated_results)

    # Wrong weights: malicious server ignores sample-count weighting.
    wrong_weights = equal_weight_average(client_results)

    # Stale: server returns the model from before this round.
    stale = {
        name: tensor.detach().clone()
        for name, tensor in previous_state.items()
    }

    return {
        "honest": honest,
        "client_omission": omission,
        "client_duplication": duplication,
        "incorrect_equal_weights": wrong_weights,
        "stale_model": stale,
    }


def train_clients_once(clients, global_model, device):
    results = []
    for client in clients:
        result = client.train(global_model=global_model, device=device)
        results.append(result)
        print(
            f"  Client {result['client_id']}: "
            f"loss={result['loss']:.4f}, "
            f"samples={result['number_of_samples']}"
        )
    return results


def main():
    set_random_seeds()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Trusted safe rounds: {SAFE_ROUNDS}")
    print(
        f"Detector: window={WINDOW_SIZE}, z={Z_THRESHOLD}, "
        f"required warnings={REQUIRED_WARNINGS}"
    )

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

    print("\n" + "=" * 92)
    print("Step 4 - Real PathMNIST Malicious-Server Detection")
    print("=" * 92)

    # ------------------------------------------------------------------
    # Safe phase: real honest PathMNIST FedAvg updates.
    # ------------------------------------------------------------------
    for round_number in range(1, SAFE_ROUNDS + 1):
        print(f"\nSafe federated round {round_number}/{SAFE_ROUNDS}")

        previous_global = model_vector(global_model)
        client_results = train_clients_once(clients, global_model, device)

        honest_state = weighted_fedavg(client_results)
        global_model.load_state_dict(honest_state)

        current_global = model_vector(global_model)
        server_update = current_global - previous_global

        detector.add_safe_update(server_update)

        print(
            f"  TRUSTED update stored | "
            f"L2 norm={np.linalg.norm(server_update):.6f}"
        )

    # ------------------------------------------------------------------
    # Attack round: train clients exactly ONCE.
    # ------------------------------------------------------------------
    print("\n" + "=" * 92)
    print("Attack evaluation round")
    print("=" * 92)

    previous_state = copy.deepcopy(global_model.state_dict())
    previous_vector = state_to_vector(previous_state)

    attack_round_results = train_clients_once(
        clients, global_model, device
    )

    candidates = build_attack_candidates(
        attack_round_results,
        previous_state,
    )

    honest_vector = state_to_vector(candidates["honest"])

    print("\nAll candidates below use:")
    print("  - the same pre-attack global model")
    print("  - the same five trained client updates")
    print("  - the same frozen detector baseline")
    print("  - learn_if_accepted=False")
    print()

    header = (
        f"{'Server case':25s} "
        f"{'||W-W_h||':>11s} "
        f"{'cos':>9s} "
        f"{'norm':>10s} "
        f"{'cos-z':>9s} "
        f"{'norm-z':>9s} "
        f"{'warn':>6s} "
        f"{'decision':>9s}"
    )
    print(header)
    print("-" * len(header))

    results = {}

    for name, candidate_state in candidates.items():
        candidate_vector = state_to_vector(candidate_state)

        # What the client observes is the global movement from W_(t-1).
        candidate_update = candidate_vector - previous_vector

        # Important: frozen comparison. Even ACCEPT does not update baseline.
        result = detector.evaluate(
            candidate_update,
            learn_if_accepted=False,
        )

        deviation_from_honest = float(
            np.linalg.norm(candidate_vector - honest_vector)
        )

        results[name] = {
            "deviation": deviation_from_honest,
            "result": result,
        }

        print(
            f"{name:25s} "
            f"{deviation_from_honest:11.6f} "
            f"{result.cosine_similarity:9.5f} "
            f"{result.update_norm:10.6f} "
            f"{result.cosine_z_score:9.3f} "
            f"{result.norm_z_score:9.3f} "
            f"{result.warning_count:>3d}/2 "
            f"{result.decision:>9s}"
        )

    print("\n" + "=" * 92)
    print("Interpretation")
    print("=" * 92)
    print("Expected label: honest=ACCEPT; all four malicious cases=REJECT.")
    print(
        "Do not change thresholds after seeing these results. "
        "Accepted attacks are detector false negatives and are important "
        "experimental findings."
    )
    print(
        "The stale case returns the pre-round model, so its server update is "
        "zero. The other attacks manipulate the same real client submissions."
    )


if __name__ == "__main__":
    main()

