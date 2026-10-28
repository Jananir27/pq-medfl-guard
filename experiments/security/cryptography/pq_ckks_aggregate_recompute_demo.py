"""Step 6A: deterministic verification of CKKS aggregation by recomputation.

Uses the project's existing CKKSAggregator. The verifier independently
recomputes the prescribed weighted CKKS aggregate from the authenticated
client ciphertexts and compares the DECRYPTED returned aggregate against the
independently recomputed aggregate.

Important:
- This is redundant recomputation, not a succinct proof.
- We compare decoded aggregate values within a numerical tolerance because
  CKKS is approximate arithmetic and ciphertext byte equality is not the
  right correctness criterion.
- All attack candidates are built from the exact same encrypted client inputs.
"""

import time

import numpy as np

from src.security.ckks_utils import CKKSAggregator


NUM_CLIENTS = 5
VECTOR_LENGTH = 10000
SAMPLE_COUNTS = [17999, 17999, 17999, 17999, 18000]
ATOL = 1e-6
RTOL = 1e-5


def decrypt(ckks, ciphertexts):
    return ckks.decrypt_vector(ciphertexts, VECTOR_LENGTH)


def verify_returned_aggregate(ckks, returned, expected):
    """Compare decoded CKKS results using approximate numerical equality."""
    returned_plain = decrypt(ckks, returned)
    expected_plain = decrypt(ckks, expected)

    diff = returned_plain - expected_plain
    l2_error = float(np.linalg.norm(diff))
    max_abs_error = float(np.max(np.abs(diff)))

    accepted = bool(
        np.allclose(
            returned_plain,
            expected_plain,
            rtol=RTOL,
            atol=ATOL,
        )
    )
    return accepted, l2_error, max_abs_error


def main():
    print("=" * 100)
    print("Step 6A - Independent CKKS Aggregate Recomputation")
    print("=" * 100)

    rng = np.random.default_rng(42)
    client_updates = [
        rng.normal(0.0, 0.01, size=VECTOR_LENGTH).astype(np.float64)
        for _ in range(NUM_CLIENTS)
    ]

    ckks = CKKSAggregator()

    encrypted_updates = []
    encryption_start = time.perf_counter()
    for update in client_updates:
        encrypted_updates.append(ckks.encrypt_vector(update))
    encryption_time = time.perf_counter() - encryption_start

    # Independent verifier computes the prescribed aggregate from all
    # authenticated ciphertexts and authenticated sample counts.
    verifier_start = time.perf_counter()
    expected = ckks.aggregate_weighted(
        encrypted_updates,
        SAMPLE_COUNTS,
    )
    verifier_recompute_time = time.perf_counter() - verifier_start

    # Honest server: same prescribed computation.
    honest = ckks.aggregate_weighted(
        encrypted_updates,
        SAMPLE_COUNTS,
    )

    # Omission: silently exclude Client 5.
    omission = ckks.aggregate_weighted(
        encrypted_updates[:-1],
        SAMPLE_COUNTS[:-1],
    )

    # Duplication: count Client 1 twice.
    duplication = ckks.aggregate_weighted(
        encrypted_updates + [encrypted_updates[0]],
        SAMPLE_COUNTS + [SAMPLE_COUNTS[0]],
    )

    # Wrong weights: deliberately bias Client 1 to 50%, split the remaining
    # 50% equally across Clients 2-5. aggregate_weighted normalizes counts, so
    # these integer pseudo-counts encode [0.50, 0.125, 0.125, 0.125, 0.125].
    malicious_weights = [50000, 12500, 12500, 12500, 12500]
    wrong_weights = ckks.aggregate_weighted(
        encrypted_updates,
        malicious_weights,
    )

    # Stale: use an independently encrypted old aggregate-like vector.
    # This represents a returned aggregate from a different/previous round.
    stale_plain = rng.normal(0.0, 0.01, size=VECTOR_LENGTH).astype(np.float64)
    stale = ckks.encrypt_vector(stale_plain)

    cases = {
        "honest": honest,
        "client_omission": omission,
        "client_duplication": duplication,
        "wrong_weights": wrong_weights,
        "stale_aggregate": stale,
    }

    print(f"Clients                    : {NUM_CLIENTS}")
    print(f"Vector length/client       : {VECTOR_LENGTH}")
    print(f"Ciphertext chunks/client   : {len(encrypted_updates[0])}")
    print(f"Total encryption time      : {encryption_time:.6f} s")
    print(f"Verifier recompute time    : {verifier_recompute_time:.6f} s")
    print(f"Comparison tolerances      : atol={ATOL}, rtol={RTOL}")
    print()

    header = (
        f"{'Server case':24s} "
        f"{'Expected':>10s} "
        f"{'Observed':>10s} "
        f"{'L2 error':>14s} "
        f"{'Max abs err':>14s} "
        f"{'Verify (s)':>12s}"
    )
    print(header)
    print("-" * len(header))

    for name, returned in cases.items():
        start = time.perf_counter()
        accepted, l2_error, max_abs_error = verify_returned_aggregate(
            ckks,
            returned,
            expected,
        )
        verify_time = time.perf_counter() - start

        expected_decision = "ACCEPT" if name == "honest" else "REJECT"
        observed_decision = "ACCEPT" if accepted else "REJECT"

        print(
            f"{name:24s} "
            f"{expected_decision:>10s} "
            f"{observed_decision:>10s} "
            f"{l2_error:14.6e} "
            f"{max_abs_error:14.6e} "
            f"{verify_time:12.6f}"
        )

    print("\nInterpretation:")
    print(
        "The verifier independently recomputes the prescribed weighted CKKS "
        "aggregate from the authenticated ciphertext inputs. A server result "
        "is accepted only when its decoded value matches that recomputation "
        "within CKKS numerical tolerance."
    )
    print(
        "This detects dishonest aggregation in this prototype, but it is "
        "verification by redundant recomputation—not a zero-knowledge proof "
        "or succinct verifiable-computation scheme."
    )


if __name__ == "__main__":
    main()

