import random
import time

import numpy as np
import torch

from src.security.ckks_utils import CKKSAggregator
from client import FLClient
from config import NUM_CLIENTS, NUM_ROUNDS, RANDOM_SEED
from src.data.dataset import create_data_loaders
from src.utils.metrics import evaluate_model
from src.cnn.model import MedicalCNN
from src.federated.model_utils import (
    flatten_state_dict,
    restore_state_dict,
)
from server import weighted_fedavg


def set_random_seeds():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)


def main():
    set_random_seeds()

    device = torch.device("cpu")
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

    ckks = CKKSAggregator()

    for round_number in range(
        1,
        NUM_ROUNDS + 1,
    ):
        print(
            f"\nCKKS federated round "
            f"{round_number}/{NUM_ROUNDS}"
        )

        global_vector, metadata = (
            flatten_state_dict(
                global_model.state_dict()
            )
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
                f"loss={result['loss']:.4f}"
            )

        # Plaintext FedAvg is retained only
        # as an experimental reference.
        plaintext_aggregated_state = (
            weighted_fedavg(client_results)
        )

        plaintext_aggregate_vector, _ = (
            flatten_state_dict(
                plaintext_aggregated_state
            )
        )

        total_samples = sum(
            result["number_of_samples"]
            for result in client_results
        )

        encrypted_client_updates = []

        encryption_start = time.time()

        for result in client_results:
            local_vector, _ = flatten_state_dict(
                result["model_parameters"]
            )

            # Client encrypts an unweighted update; the server performs FedAvg.
            local_update = local_vector - global_vector

            encrypted_update = (
                ckks.encrypt_vector(
                    local_update
                )
            )

            encrypted_client_updates.append(
                encrypted_update
            )

        encryption_time = (
            time.time() - encryption_start
        )

        aggregation_start = time.time()

        encrypted_aggregate = (
            ckks.aggregate_weighted(
                encrypted_client_updates,
                [result["number_of_samples"] for result in client_results],
            )
        )

        aggregation_time = (
            time.time() - aggregation_start
        )

        decryption_start = time.time()

        decrypted_aggregate_update = (
            ckks.decrypt_vector(
                encrypted_aggregate,
                original_length=len(
                    global_vector
                ),
            )
        )

        decryption_time = (
            time.time() - decryption_start
        )

        ckks_global_vector = (
            global_vector
            + decrypted_aggregate_update
        )

        aggregation_error = np.abs(
            ckks_global_vector
            - plaintext_aggregate_vector
        )

        print(
            f"Maximum CKKS error: "
            f"{aggregation_error.max():.10f}"
        )

        print(
            f"Mean CKKS error: "
            f"{aggregation_error.mean():.10f}"
        )

        print(
            f"Encryption time: "
            f"{encryption_time:.2f} seconds"
        )

        print(
            f"Server aggregation time: "
            f"{aggregation_time:.2f} seconds"
        )

        print(
            f"Decryption time: "
            f"{decryption_time:.2f} seconds"
        )

        restored_state = restore_state_dict(
            ckks_global_vector,
            metadata,
        )

        global_model.load_state_dict(
            restored_state
        )

        model_metrics = evaluate_model(
            global_model,
            test_loader,
            device,
        )

        print(
            f"Accuracy="
            f"{model_metrics['accuracy']:.4f}, "
            f"Macro-F1="
            f"{model_metrics['macro_f1']:.4f}, "
            f"AUROC="
            f"{model_metrics['auroc']:.4f}"
        )


if __name__ == "__main__":
    main()

