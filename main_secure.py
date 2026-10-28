"""Five-client CKKS FedAvg with ML-DSA authenticated submissions."""
import time

import numpy as np
import torch

from src.security.ckks_utils import CKKSAggregator
from client import FLClient
from config import (
    DATA_PARTITION, DIRICHLET_ALPHA, MIN_CLIENTS_PER_ROUND,
    NUM_CLIENTS, NUM_ROUNDS, PARTICIPATION_RATE, RANDOM_SEED,
)
from src.data.dataset import create_data_loaders
from src.utils.experiment_utils import save_history, select_clients, set_random_seeds
from src.utils.metrics import evaluate_model
from src.security.mldsa_utils import MLDSAClient
from src.cnn.model import MedicalCNN
from src.federated.model_utils import flatten_state_dict, restore_state_dict
from server import SecureAggregationServer, weighted_fedavg
from src.security.submission import create_submission


def main():
    set_random_seeds(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    client_loaders, test_loader = create_data_loaders()
    clients = [FLClient(i, client_loaders[i - 1]) for i in range(1, NUM_CLIENTS + 1)]

    signers = {i: MLDSAClient(i) for i in range(1, NUM_CLIENTS + 1)}
    server = SecureAggregationServer(
        {i: signer.public_key for i, signer in signers.items()}
    )
    ckks = CKKSAggregator()
    global_model = MedicalCNN().to(device)
    history = []

    for round_number in range(1, NUM_ROUNDS + 1):
        selected = select_clients(
            clients, PARTICIPATION_RATE, MIN_CLIENTS_PER_ROUND,
            RANDOM_SEED + round_number,
        )
        print(f"\nRound {round_number}: selected {[c.client_id for c in selected]}")
        global_vector, metadata = flatten_state_dict(global_model.state_dict())
        accepted_ciphertexts, accepted_counts, accepted_results = [], [], []
        encrypt_time = sign_time = verify_time = communication_bytes = 0

        for client in selected:
            result = client.train(global_model, device)
            local_vector, _ = flatten_state_dict(result["model_parameters"])
            unweighted_update = local_vector - global_vector

            start = time.perf_counter()
            encrypted_update = ckks.encrypt_vector(unweighted_update)
            encrypt_time += time.perf_counter() - start

            submission = create_submission(
                client.client_id, round_number, round_number - 1,
                result["number_of_samples"], encrypted_update,
                signers[client.client_id],
            )
            sign_time += submission["signing_time"]
            communication_bytes += (
                sum(len(value) for value in submission["serialized_chunks"])
                + len(submission["signature"])
            )
            valid, reason, elapsed = server.verify_submission(
                submission, round_number, round_number - 1
            )
            verify_time += elapsed
            print(f"Client {client.client_id}: {reason}")
            if valid:
                accepted_ciphertexts.append(submission["encrypted_chunks"])
                accepted_counts.append(submission["number_of_samples"])
                accepted_results.append(result)

        if len(accepted_ciphertexts) < MIN_CLIENTS_PER_ROUND:
            print("Round skipped: insufficient accepted clients")
            continue

        start = time.perf_counter()
        encrypted_aggregate = ckks.aggregate_weighted(
            accepted_ciphertexts, accepted_counts
        )
        aggregation_time = time.perf_counter() - start

        start = time.perf_counter()
        aggregate_update = ckks.decrypt_vector(encrypted_aggregate, len(global_vector))
        decryption_time = time.perf_counter() - start
        secure_vector = global_vector + aggregate_update

        # Plaintext is used only as a reference for CKKS approximation error.
        reference_state = weighted_fedavg(accepted_results)
        reference_vector, _ = flatten_state_dict(reference_state)
        error = np.abs(secure_vector - reference_vector)

        global_model.load_state_dict(restore_state_dict(secure_vector, metadata))
        scores = evaluate_model(global_model, test_loader, device)
        row = {
            "round": round_number,
            "selected_clients": len(selected),
            "accepted_clients": len(accepted_ciphertexts),
            **scores,
            "ckks_mean_absolute_error": float(error.mean()),
            "ckks_max_absolute_error": float(error.max()),
            "encryption_seconds": encrypt_time,
            "aggregation_seconds": aggregation_time,
            "decryption_seconds": decryption_time,
            "mldsa_signing_seconds": sign_time,
            "mldsa_verification_seconds": verify_time,
            "communication_bytes": communication_bytes,
        }
        history.append(row)
        print(row)

    save_history(history, "secure_fl_results.csv", {
        "seed": RANDOM_SEED, "clients": NUM_CLIENTS, "rounds": NUM_ROUNDS,
        "partition": DATA_PARTITION, "dirichlet_alpha": DIRICHLET_ALPHA,
        "participation_rate": PARTICIPATION_RATE,
    })
    torch.save(global_model.state_dict(), "results/secure_global_model.pt")
    print("\nSecure experiment completed; results/secure_fl_results.csv saved.")


if __name__ == "__main__":
    main()

