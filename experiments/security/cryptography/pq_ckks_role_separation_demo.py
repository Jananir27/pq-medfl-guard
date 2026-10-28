"""Step 6B: separate CKKS server and verifier roles.

This prototype keeps the CKKS secret key only in the client-side verifier.
The untrusted server receives ciphertext objects and performs weighted
homomorphic aggregation, but it is never given a decrypt method or secret-key
reference.

The verifier:
  1. owns the CKKS keypair;
  2. encrypts client-side inputs for this standalone demonstration;
  3. independently recomputes the prescribed aggregate;
  4. decrypts server and expected aggregates;
  5. accepts only numerically matching results.

This is still redundant recomputation, not a succinct cryptographic proof.
"""

import copy
import math
import time

import numpy as np
from Pyfhel import Pyfhel

from config import CKKS_POLY_MODULUS_DEGREE, CKKS_QI_SIZES, CKKS_SCALE_BITS


NUM_CLIENTS = 5
VECTOR_LENGTH = 10000
SAMPLE_COUNTS = [17999, 17999, 17999, 17999, 18000]
ATOL = 1e-6
RTOL = 1e-5


class ClientSideCKKSVerifier:
    """Trusted client/auditor role: owns CKKS secret-key capability."""

    def __init__(self):
        self.he = Pyfhel()
        self.polynomial_degree = CKKS_POLY_MODULUS_DEGREE
        self.number_of_slots = self.polynomial_degree // 2

        self.he.contextGen(
            scheme="CKKS",
            n=self.polynomial_degree,
            scale=2**CKKS_SCALE_BITS,
            qi_sizes=CKKS_QI_SIZES,
        )
        self.he.keyGen()

        print("Verifier generated CKKS context and keypair.")
        print(f"Available slots per ciphertext: {self.number_of_slots}")

    def encrypt_vector(self, vector):
        encrypted_chunks = []
        number_of_chunks = math.ceil(len(vector) / self.number_of_slots)

        for chunk_index in range(number_of_chunks):
            start = chunk_index * self.number_of_slots
            end = min(start + self.number_of_slots, len(vector))
            chunk = vector[start:end]

            if len(chunk) < self.number_of_slots:
                chunk = np.pad(
                    chunk,
                    (0, self.number_of_slots - len(chunk)),
                )

            encrypted_chunks.append(self.he.encryptFrac(chunk))

        return encrypted_chunks

    def decrypt_vector(self, encrypted_chunks, original_length):
        decoded = [
            np.asarray(self.he.decryptFrac(chunk))
            for chunk in encrypted_chunks
        ]
        return np.concatenate(decoded)[:original_length]

    def recompute_expected(self, encrypted_updates, sample_counts):
        return weighted_ckks_aggregate(encrypted_updates, sample_counts)

    def verify(self, returned, expected, original_length):
        returned_plain = self.decrypt_vector(returned, original_length)
        expected_plain = self.decrypt_vector(expected, original_length)

        difference = returned_plain - expected_plain
        l2_error = float(np.linalg.norm(difference))
        max_abs_error = float(np.max(np.abs(difference)))

        accepted = bool(
            np.allclose(
                returned_plain,
                expected_plain,
                atol=ATOL,
                rtol=RTOL,
            )
        )
        return accepted, l2_error, max_abs_error


class UntrustedCKKSServer:
    """Aggregation-only role.

    Deliberately has no Pyfhel key owner, decrypt method, or secret-key field.
    It operates only on ciphertext objects supplied by clients/verifier.
    """

    @staticmethod
    def aggregate_weighted(encrypted_updates, sample_counts):
        return weighted_ckks_aggregate(encrypted_updates, sample_counts)


def weighted_ckks_aggregate(encrypted_updates, sample_counts):
    """Weighted homomorphic aggregation requiring no decryption."""
    if not encrypted_updates:
        raise ValueError("No encrypted updates supplied")
    if len(encrypted_updates) != len(sample_counts):
        raise ValueError("Updates and sample counts must have equal length")

    total_samples = sum(sample_counts)
    if total_samples <= 0:
        raise ValueError("Total sample count must be positive")

    number_of_chunks = len(encrypted_updates[0])
    aggregate = []

    for chunk_index in range(number_of_chunks):
        aggregated_chunk = None

        for encrypted_update, count in zip(encrypted_updates, sample_counts):
            weighted_chunk = copy.copy(encrypted_update[chunk_index])
            weighted_chunk *= count / total_samples

            aggregated_chunk = (
                weighted_chunk
                if aggregated_chunk is None
                else aggregated_chunk + weighted_chunk
            )

        aggregate.append(aggregated_chunk)

    return aggregate


def main():
    print("=" * 100)
    print("Step 6B - Separated CKKS Server / Client-Verifier Roles")
    print("=" * 100)

    rng = np.random.default_rng(42)
    updates = [
        rng.normal(0.0, 0.01, size=VECTOR_LENGTH).astype(np.float64)
        for _ in range(NUM_CLIENTS)
    ]

    verifier = ClientSideCKKSVerifier()
    server = UntrustedCKKSServer()

    encrypted_updates = [verifier.encrypt_vector(x) for x in updates]

    verifier_start = time.perf_counter()
    expected = verifier.recompute_expected(
        encrypted_updates,
        SAMPLE_COUNTS,
    )
    recompute_time = time.perf_counter() - verifier_start

    honest = server.aggregate_weighted(
        encrypted_updates,
        SAMPLE_COUNTS,
    )

    omission = server.aggregate_weighted(
        encrypted_updates[:-1],
        SAMPLE_COUNTS[:-1],
    )

    duplication = server.aggregate_weighted(
        encrypted_updates + [encrypted_updates[0]],
        SAMPLE_COUNTS + [SAMPLE_COUNTS[0]],
    )

    wrong_weights = server.aggregate_weighted(
        encrypted_updates,
        [50000, 12500, 12500, 12500, 12500],
    )

    stale_plain = rng.normal(
        0.0, 0.01, size=VECTOR_LENGTH
    ).astype(np.float64)
    stale = verifier.encrypt_vector(stale_plain)

    cases = {
        "honest": honest,
        "client_omission": omission,
        "client_duplication": duplication,
        "wrong_weights": wrong_weights,
        "stale_aggregate": stale,
    }

    print(f"Server has decrypt method    : {hasattr(server, 'decrypt_vector')}")
    print(f"Server has CKKS key owner    : {hasattr(server, 'he')}")
    print(f"Verifier has decrypt method  : {hasattr(verifier, 'decrypt_vector')}")
    print(f"Verifier recompute time      : {recompute_time:.6f} s")
    print()

    header = (
        f"{'Server case':24s} "
        f"{'Expected':>10s} "
        f"{'Observed':>10s} "
        f"{'L2 error':>14s} "
        f"{'Max abs err':>14s}"
    )
    print(header)
    print("-" * len(header))

    for name, returned in cases.items():
        accepted, l2_error, max_abs_error = verifier.verify(
            returned,
            expected,
            VECTOR_LENGTH,
        )

        expected_decision = "ACCEPT" if name == "honest" else "REJECT"
        observed = "ACCEPT" if accepted else "REJECT"

        print(
            f"{name:24s} "
            f"{expected_decision:>10s} "
            f"{observed:>10s} "
            f"{l2_error:14.6e} "
            f"{max_abs_error:14.6e}"
        )

    print("\nSecurity/trust interpretation:")
    print("  - Untrusted server performs homomorphic aggregation only.")
    print("  - Client-side verifier owns CKKS decryption capability.")
    print("  - Verifier independently recomputes the prescribed aggregate.")
    print("  - This prototype does NOT implement threshold CKKS.")
    print(
        "  - In the final integrated protocol, authenticated transcript records "
        "from Steps 5A-5C determine the allowed clients, round and weights."
    )


if __name__ == "__main__":
    main()

