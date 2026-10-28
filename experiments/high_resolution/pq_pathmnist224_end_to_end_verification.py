"""Step 8D: end-to-end PathMNIST-224 PQ-secure FL verification.

One real high-resolution FL round:
PathMNIST-224 -> HighResMedicalCNN -> five client updates -> CKKS ->
ML-DSA authenticated submissions -> keyless homomorphic aggregation ->
independent client-side verification.

No existing project file is modified.
"""

import copy
import time

import numpy as np
import torch

from src.security.ckks_utils import CKKSAggregator
from client import FLClient
from config import NUM_CLIENTS, RANDOM_SEED
from src.data.dataset_highres import create_highres_data_loaders
from src.utils.experiment_utils import set_random_seeds
from src.security.mldsa_utils import MLDSAClient
from src.cnn.model_highres import HighResMedicalCNN
from src.federated.model_utils import flatten_state_dict
from server import SecureAggregationServer
from src.security.submission import create_submission


ROUND_ID = 1
MODEL_VERSION = 0
ATOL = 1e-6
RTOL = 1e-5


def weighted_ckks_aggregate(encrypted_updates, sample_counts):
    if not encrypted_updates:
        raise ValueError("No encrypted updates")
    if len(encrypted_updates) != len(sample_counts):
        raise ValueError("Updates/counts length mismatch")

    total = sum(sample_counts)
    if total <= 0:
        raise ValueError("Total sample count must be positive")

    aggregate = []
    for chunk_index in range(len(encrypted_updates[0])):
        aggregated_chunk = None
        for encrypted_update, count in zip(encrypted_updates, sample_counts):
            weighted_chunk = copy.copy(encrypted_update[chunk_index])
            weighted_chunk *= count / total
            aggregated_chunk = (
                weighted_chunk
                if aggregated_chunk is None
                else aggregated_chunk + weighted_chunk
            )
        aggregate.append(aggregated_chunk)
    return aggregate


class UntrustedAggregationRole:
    """Aggregation-only role: deliberately owns no CKKS key/decryptor."""

    @staticmethod
    def aggregate(encrypted_updates, sample_counts):
        return weighted_ckks_aggregate(encrypted_updates, sample_counts)


def verify_aggregate(ckks_verifier, returned, expected, vector_length):
    returned_plain = ckks_verifier.decrypt_vector(returned, vector_length)
    expected_plain = ckks_verifier.decrypt_vector(expected, vector_length)
    difference = returned_plain - expected_plain

    return {
        "accepted": bool(
            np.allclose(returned_plain, expected_plain, atol=ATOL, rtol=RTOL)
        ),
        "l2_error": float(np.linalg.norm(difference)),
        "max_abs_error": float(np.max(np.abs(difference))),
    }


def main():
    set_random_seeds(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 108)
    print("Step 8D - PathMNIST-224 + CKKS + ML-DSA + Malicious-Server Verification")
    print("=" * 108)
    print(f"Using device: {device}")

    client_loaders, _ = create_highres_data_loaders()
    clients = [
        FLClient(i, client_loaders[i - 1])
        for i in range(1, NUM_CLIENTS + 1)
    ]

    signers = {i: MLDSAClient(i) for i in range(1, NUM_CLIENTS + 1)}
    authentication_server = SecureAggregationServer(
        {i: signer.public_key for i, signer in signers.items()}
    )

    ckks_verifier = CKKSAggregator()
    aggregation_server = UntrustedAggregationRole()

    global_model = HighResMedicalCNN().to(device)
    global_vector, _ = flatten_state_dict(global_model.state_dict())
    vector_length = len(global_vector)

    print(f"High-resolution model vector length : {vector_length}")
    print(f"CKKS chunks expected/client         : {(vector_length + 8191) // 8192}")
    print(f"Untrusted aggregation has key       : {hasattr(aggregation_server, 'he')}")
    print(f"Untrusted aggregation can decrypt   : {hasattr(aggregation_server, 'decrypt_vector')}")
    print()

    accepted_ciphertexts = []
    accepted_counts = []
    accepted_client_ids = []

    total_encrypt = 0.0
    total_sign = 0.0
    total_verify = 0.0
    communication_bytes = 0

    print("Training, encrypting and authenticating five PathMNIST-224 clients")
    print("-" * 108)

    for client in clients:
        result = client.train(global_model, device)

        local_vector, _ = flatten_state_dict(result["model_parameters"])
        update = local_vector - global_vector

        start = time.perf_counter()
        encrypted_update = ckks_verifier.encrypt_vector(update)
        total_encrypt += time.perf_counter() - start

        submission = create_submission(
            client_id=client.client_id,
            round_number=ROUND_ID,
            model_version=MODEL_VERSION,
            number_of_samples=result["number_of_samples"],
            encrypted_chunks=encrypted_update,
            signer=signers[client.client_id],
        )
        total_sign += submission["signing_time"]
        communication_bytes += (
            sum(len(x) for x in submission["serialized_chunks"])
            + len(submission["signature"])
        )

        valid, reason, elapsed = authentication_server.verify_submission(
            submission,
            expected_round=ROUND_ID,
            expected_model_version=MODEL_VERSION,
        )
        total_verify += elapsed

        print(
            f"Client {client.client_id}: loss={result['loss']:.4f}, "
            f"samples={result['number_of_samples']}, ML-DSA={reason}, "
            f"chunks={len(encrypted_update)}"
        )

        if not valid:
            raise RuntimeError(
                f"Client {client.client_id} failed authentication: {reason}"
            )

        accepted_ciphertexts.append(submission["encrypted_chunks"])
        accepted_counts.append(submission["number_of_samples"])
        accepted_client_ids.append(submission["client_id"])

    print()
    print(f"Authenticated clients           : {accepted_client_ids}")
    print(f"Authenticated sample counts     : {accepted_counts}")
    print(f"Total CKKS encryption time      : {total_encrypt:.6f} s")
    print(f"Total ML-DSA signing time       : {total_sign:.6f} s")
    print(f"Total ML-DSA verification time  : {total_verify:.6f} s")
    print(f"Submission communication bytes  : {communication_bytes}")
    print(f"Submission communication MB     : {communication_bytes / 1_000_000:.3f}")

    start = time.perf_counter()
    expected = weighted_ckks_aggregate(accepted_ciphertexts, accepted_counts)
    recompute_time = time.perf_counter() - start

    honest = aggregation_server.aggregate(accepted_ciphertexts, accepted_counts)
    omission = aggregation_server.aggregate(
        accepted_ciphertexts[:-1], accepted_counts[:-1]
    )
    duplication = aggregation_server.aggregate(
        accepted_ciphertexts + [accepted_ciphertexts[0]],
        accepted_counts + [accepted_counts[0]],
    )

    malicious_weights = [50000, 12500, 12500, 12500, 12500]
    wrong_weights = aggregation_server.aggregate(
        accepted_ciphertexts, malicious_weights
    )

    zero_update = np.zeros(vector_length, dtype=np.float64)
    stale = ckks_verifier.encrypt_vector(zero_update)

    cases = {
        "honest": honest,
        "client_omission": omission,
        "client_duplication": duplication,
        "wrong_weights": wrong_weights,
        "stale_model": stale,
    }

    print()
    print(f"Verifier CKKS recompute time    : {recompute_time:.6f} s")
    print(f"Comparison tolerances           : atol={ATOL}, rtol={RTOL}")
    print()
    print(
        f"{'Server case':24s} {'Expected':>10s} {'Observed':>10s} "
        f"{'L2 error':>14s} {'Max abs err':>14s} {'Verify (s)':>12s}"
    )
    print("-" * 94)

    all_correct = True
    for name, returned in cases.items():
        start = time.perf_counter()
        result = verify_aggregate(
            ckks_verifier, returned, expected, vector_length
        )
        elapsed = time.perf_counter() - start

        expected_decision = "ACCEPT" if name == "honest" else "REJECT"
        observed_decision = "ACCEPT" if result["accepted"] else "REJECT"
        all_correct &= expected_decision == observed_decision

        print(
            f"{name:24s} {expected_decision:>10s} {observed_decision:>10s} "
            f"{result['l2_error']:14.6e} {result['max_abs_error']:14.6e} "
            f"{elapsed:12.6f}"
        )

    print()
    print("=" * 108)
    print("Step 8D summary")
    print("=" * 108)
    print(f"PathMNIST resolution                       : 224x224")
    print(f"High-resolution model vector length        : {vector_length}")
    print(f"All five ML-DSA submissions authenticated : {len(accepted_ciphertexts) == NUM_CLIENTS}")
    print(f"Untrusted aggregation role has CKKS key   : {hasattr(aggregation_server, 'he')}")
    print(f"Untrusted aggregation role can decrypt    : {hasattr(aggregation_server, 'decrypt_vector')}")
    print(f"All attack decisions matched expectation  : {all_correct}")
    print()
    print(
        "This is verification by independent encrypted recomputation, "
        "not a zero-knowledge or succinct proof of server computation."
    )


if __name__ == "__main__":
    main()

