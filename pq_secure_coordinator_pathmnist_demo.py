"""
Step 10A: Real PathMNIST + CKKS + ML-DSA + Minimal Trusted Secure Coordinator.

Purpose
-------
Demonstrate the lightweight architecture in which a minimal trusted coordinator:
1. authenticates the complete client submission set,
2. rejects malformed/incomplete/stale/duplicate submissions BEFORE aggregation,
3. derives FedAvg weights internally from authenticated sample counts, and
4. performs CKKS FedAvg exactly ONCE.

There is NO independent CKKS aggregate recomputation in this experiment.

Threat-model note
-----------------
This prototype assumes the minimal coordinator executes its small deterministic
validation/aggregation code correctly. It protects against malformed or replayed
client submissions and removes server-side freedom to omit/duplicate accepted
clients or choose arbitrary FedAvg weights after validation. It is NOT a
cryptographic proof against a malicious coordinator itself.
"""

import copy
import time

import numpy as np
import torch

from src.security.ckks_utils import CKKSAggregator
from client import FLClient
from config import NUM_CLIENTS, RANDOM_SEED
from src.data.dataset import create_data_loaders
from src.utils.experiment_utils import set_random_seeds
from src.security.mldsa_utils import MLDSAClient, verify_signature
from src.cnn.model import MedicalCNN
from src.federated.model_utils import flatten_state_dict
from src.security.submission import calculate_ciphertext_hash, create_signed_message, create_submission


ROUND_ID = 1
MODEL_VERSION = 0


def weighted_ckks_aggregate(encrypted_updates, sample_counts):
    """Perform the prescribed weighted CKKS FedAvg exactly once."""
    if not encrypted_updates:
        raise ValueError("No encrypted updates")
    if len(encrypted_updates) != len(sample_counts):
        raise ValueError("Updates/counts length mismatch")

    total_samples = sum(sample_counts)
    if total_samples <= 0:
        raise ValueError("Total sample count must be positive")

    aggregate = []

    for chunk_index in range(len(encrypted_updates[0])):
        aggregated_chunk = None

        for encrypted_update, count in zip(encrypted_updates, sample_counts):
            # Copy so that scalar multiplication does not mutate the client's
            # authenticated ciphertext object.
            weighted_chunk = copy.copy(encrypted_update[chunk_index])
            weighted_chunk *= count / total_samples

            aggregated_chunk = (
                weighted_chunk
                if aggregated_chunk is None
                else aggregated_chunk + weighted_chunk
            )

        aggregate.append(aggregated_chunk)

    return aggregate


class MinimalSecureCoordinator:
    """
    Small trusted computing base for one FL round.

    Important design property:
    aggregate_round() is the only method that performs CKKS FedAvg, and it
    calls weighted_ckks_aggregate() exactly once after the entire submission
    set has passed validation.
    """

    def __init__(self, client_public_keys, expected_client_ids):
        self.client_public_keys = dict(client_public_keys)
        self.expected_client_ids = set(expected_client_ids)
        self.ckks_fedavg_calls = 0

    def _verify_one(self, submission, expected_round, expected_model_version):
        client_id = submission["client_id"]

        if client_id not in self.client_public_keys:
            return False, "unknown client", 0.0

        if submission["round_number"] != expected_round:
            return False, "invalid/stale round", 0.0

        if submission["model_version"] != expected_model_version:
            return False, "invalid model version", 0.0

        if submission["number_of_samples"] <= 0:
            return False, "invalid sample count", 0.0

        recalculated_hash = calculate_ciphertext_hash(
            submission["serialized_chunks"]
        )
        if recalculated_hash != submission["ciphertext_hash"]:
            return False, "ciphertext modified", 0.0

        expected_message = create_signed_message(
            client_id=client_id,
            round_number=submission["round_number"],
            model_version=submission["model_version"],
            number_of_samples=submission["number_of_samples"],
            ciphertext_hash=submission["ciphertext_hash"],
            submission_id=submission["submission_id"],
        )

        if expected_message != submission["signed_message"]:
            return False, "metadata modified", 0.0

        valid, verification_time = verify_signature(
            public_key=self.client_public_keys[client_id],
            message=expected_message,
            signature=submission["signature"],
        )

        if not valid:
            return False, "invalid ML-DSA signature", verification_time

        return True, "valid", verification_time

    def validate_round(self, submissions, expected_round, expected_model_version):
        """
        Validate the complete round before any CKKS aggregation is allowed.
        """
        start = time.perf_counter()

        received_ids = [s["client_id"] for s in submissions]

        # Reject duplicate client participation, even before expensive crypto.
        if len(received_ids) != len(set(received_ids)):
            return {
                "accepted": False,
                "reason": "duplicate client ID",
                "verification_time": 0.0,
                "validation_time": time.perf_counter() - start,
            }

        received_set = set(received_ids)
        if received_set != self.expected_client_ids:
            missing = sorted(self.expected_client_ids - received_set)
            unexpected = sorted(received_set - self.expected_client_ids)
            return {
                "accepted": False,
                "reason": f"participant-set mismatch; missing={missing}, unexpected={unexpected}",
                "verification_time": 0.0,
                "validation_time": time.perf_counter() - start,
            }

        total_signature_verify = 0.0

        for submission in submissions:
            valid, reason, verify_time = self._verify_one(
                submission,
                expected_round,
                expected_model_version,
            )
            total_signature_verify += verify_time

            if not valid:
                return {
                    "accepted": False,
                    "reason": f"client {submission['client_id']}: {reason}",
                    "verification_time": total_signature_verify,
                    "validation_time": time.perf_counter() - start,
                }

        return {
            "accepted": True,
            "reason": "complete authenticated round",
            "verification_time": total_signature_verify,
            "validation_time": time.perf_counter() - start,
        }

    def aggregate_round(self, submissions, expected_round, expected_model_version):
        """
        Validate first; if and only if validation succeeds, aggregate ONCE.
        """
        validation = self.validate_round(
            submissions,
            expected_round,
            expected_model_version,
        )

        if not validation["accepted"]:
            return None, validation

        # Deterministic order makes the transcript/experiment easier to audit.
        ordered = sorted(submissions, key=lambda s: s["client_id"])

        encrypted_updates = [s["encrypted_chunks"] for s in ordered]
        sample_counts = [s["number_of_samples"] for s in ordered]

        # Weights are NOT supplied by an aggregation server.
        total_samples = sum(sample_counts)
        weights = [n / total_samples for n in sample_counts]

        aggregation_start = time.perf_counter()
        encrypted_global_update = weighted_ckks_aggregate(
            encrypted_updates,
            sample_counts,
        )
        aggregation_time = time.perf_counter() - aggregation_start

        self.ckks_fedavg_calls += 1

        validation["sample_counts"] = sample_counts
        validation["weights"] = weights
        validation["aggregation_time"] = aggregation_time

        return encrypted_global_update, validation


def print_case(name, result, coordinator, calls_before):
    calls_used = coordinator.ckks_fedavg_calls - calls_before
    print(f"\n{name}")
    print("-" * 76)
    print(f"Result                    : {'ACCEPT' if result['accepted'] else 'REJECT'}")
    print(f"Reason                    : {result['reason']}")
    print(f"CKKS FedAvg calls         : {calls_used}")
    print(f"Validation time           : {result['validation_time']:.6f} s")
    print(f"ML-DSA verification time  : {result['verification_time']:.6f} s")
    if result["accepted"]:
        print(f"Derived sample counts     : {result['sample_counts']}")
        print(
            "Derived FedAvg weights    : "
            + str([round(w, 6) for w in result["weights"]])
        )
        print(f"CKKS aggregation time     : {result['aggregation_time']:.6f} s")


def main():
    set_random_seeds(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 92)
    print("STEP 10A - PathMNIST Minimal Trusted Secure Coordinator")
    print("CKKS + ML-DSA | validate first | CKKS FedAvg exactly once")
    print("=" * 92)
    print(f"Device                     : {device}")

    client_loaders, _ = create_data_loaders()
    clients = [
        FLClient(i, client_loaders[i - 1])
        for i in range(1, NUM_CLIENTS + 1)
    ]

    signers = {
        i: MLDSAClient(i)
        for i in range(1, NUM_CLIENTS + 1)
    }

    coordinator = MinimalSecureCoordinator(
        client_public_keys={
            i: signer.public_key
            for i, signer in signers.items()
        },
        expected_client_ids=range(1, NUM_CLIENTS + 1),
    )

    # CKKS key owner is used here by the experimental harness to encrypt client
    # updates and decrypt ONLY the final accepted aggregate for sanity checking.
    ckks = CKKSAggregator()

    global_model = MedicalCNN().to(device)
    global_vector, _ = flatten_state_dict(global_model.state_dict())
    vector_length = len(global_vector)

    print(f"Clients                    : {NUM_CLIENTS}")
    print(f"Model vector length        : {vector_length}")
    print()

    submissions = []
    total_encrypt = 0.0
    total_sign = 0.0
    communication_bytes = 0

    print("Creating real PathMNIST client submissions")
    print("-" * 92)

    for client in clients:
        result = client.train(global_model, device)

        local_vector, _ = flatten_state_dict(result["model_parameters"])
        update = local_vector - global_vector

        start = time.perf_counter()
        encrypted_update = ckks.encrypt_vector(update)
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
        submissions.append(submission)

        print(
            f"Client {client.client_id}: "
            f"loss={result['loss']:.4f}, "
            f"samples={result['number_of_samples']}, "
            f"chunks={len(encrypted_update)}"
        )

    print()
    print(f"Total CKKS encryption time : {total_encrypt:.6f} s")
    print(f"Total ML-DSA signing time  : {total_sign:.6f} s")
    print(f"Communication bytes        : {communication_bytes}")

    # ------------------------------------------------------------------
    # CASE 1: Honest complete round -> one and only one CKKS FedAvg.
    # ------------------------------------------------------------------
    calls_before = coordinator.ckks_fedavg_calls
    encrypted_global, honest_result = coordinator.aggregate_round(
        submissions,
        ROUND_ID,
        MODEL_VERSION,
    )
    print_case("CASE 1 - HONEST COMPLETE ROUND", honest_result, coordinator, calls_before)

    if encrypted_global is None:
        raise RuntimeError("Honest round unexpectedly rejected")

    # Decrypt ONLY final aggregate to show that a usable global update exists.
    # This is not recomputation.
    decrypt_start = time.perf_counter()
    global_update = ckks.decrypt_vector(encrypted_global, vector_length)
    decrypt_time = time.perf_counter() - decrypt_start

    print(f"Final aggregate decrypt    : {decrypt_time:.6f} s")
    print(f"Global update L2 norm      : {np.linalg.norm(global_update):.6e}")

    # ------------------------------------------------------------------
    # CASE 2: Omission -> rejected BEFORE aggregation.
    # ------------------------------------------------------------------
    calls_before = coordinator.ckks_fedavg_calls
    _, omission_result = coordinator.aggregate_round(
        submissions[:-1],
        ROUND_ID,
        MODEL_VERSION,
    )
    print_case("CASE 2 - CLIENT OMISSION", omission_result, coordinator, calls_before)

    # ------------------------------------------------------------------
    # CASE 3: Duplication -> rejected BEFORE aggregation.
    # ------------------------------------------------------------------
    calls_before = coordinator.ckks_fedavg_calls
    _, duplication_result = coordinator.aggregate_round(
        submissions + [submissions[0]],
        ROUND_ID,
        MODEL_VERSION,
    )
    print_case("CASE 3 - CLIENT DUPLICATION", duplication_result, coordinator, calls_before)

    # ------------------------------------------------------------------
    # CASE 4: Stale round metadata.
    # We must create a genuinely signed stale submission; simply editing the
    # metadata would instead be detected as signature/metadata tampering.
    # ------------------------------------------------------------------
    stale_submissions = list(submissions)
    original = submissions[0]

    stale_submission = create_submission(
        client_id=original["client_id"],
        round_number=ROUND_ID - 1,
        model_version=MODEL_VERSION,
        number_of_samples=original["number_of_samples"],
        encrypted_chunks=original["encrypted_chunks"],
        signer=signers[original["client_id"]],
    )
    stale_submissions[0] = stale_submission

    calls_before = coordinator.ckks_fedavg_calls
    _, stale_result = coordinator.aggregate_round(
        stale_submissions,
        ROUND_ID,
        MODEL_VERSION,
    )
    print_case("CASE 4 - STALE ROUND", stale_result, coordinator, calls_before)

    # ------------------------------------------------------------------
    # CASE 5: Ciphertext tampering.
    # Keep the original signature/hash but change serialized bytes. The
    # coordinator detects the mismatch before aggregation.
    # ------------------------------------------------------------------
    tampered_submissions = list(submissions)
    tampered = dict(submissions[0])
    tampered_serialized = list(tampered["serialized_chunks"])
    first = bytearray(tampered_serialized[0])
    first[-1] ^= 0x01
    tampered_serialized[0] = bytes(first)
    tampered["serialized_chunks"] = tampered_serialized
    tampered_submissions[0] = tampered

    calls_before = coordinator.ckks_fedavg_calls
    _, tamper_result = coordinator.aggregate_round(
        tampered_submissions,
        ROUND_ID,
        MODEL_VERSION,
    )
    print_case("CASE 5 - CIPHERTEXT TAMPERING", tamper_result, coordinator, calls_before)

    print()
    print("=" * 92)
    print("ARCHITECTURE RESULT")
    print("=" * 92)
    print("Honest accepted round:")
    print("  CKKS FedAvg at coordinator      : 1")
    print("  Independent CKKS recomputation  : 0")
    print()
    print("Malformed attack cases:")
    print("  omission                        : rejected before aggregation")
    print("  duplication                     : rejected before aggregation")
    print("  stale round                     : rejected before aggregation")
    print("  ciphertext tampering            : rejected before aggregation")
    print()
    print("Wrong-weight attack:")
    print("  no external FedAvg weight is accepted by the coordinator")
    print("  weights are derived internally from authenticated sample counts")
    print()
    print("IMPORTANT SECURITY SCOPE:")
    print(
        "  The minimal coordinator is trusted to execute this deterministic "
        "validation and aggregation code correctly."
    )
    print(
        "  This removes redundant CKKS recomputation, but it is not a "
        "cryptographic proof against a malicious coordinator."
    )


if __name__ == "__main__":
    main()

