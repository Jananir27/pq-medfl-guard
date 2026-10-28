"""Step 5C: authenticate a REAL CKKS ciphertext digest with REAL ML-DSA.

Uses the project's existing:
    CKKSAggregator
    submission.serialize_ciphertexts
    submission.calculate_ciphertext_hash
    MLDSAClient / verify_signature

This is a focused cryptographic binding test. It does not run PathMNIST
training; the plaintext vector represents a model-update vector and is
encrypted by the exact CKKS implementation used by main_secure.py.
"""

import json

import numpy as np

from src.security.ckks_utils import CKKSAggregator
from src.security.mldsa_utils import MLDSAClient, verify_signature
from src.security.submission import serialize_ciphertexts, calculate_ciphertext_hash


ROUND_ID = 6
CLIENT_ID = 1
SAMPLE_COUNT = 17999


def canonical_message(round_id, client_id, sample_count, ciphertext_hash):
    data = {
        "round_id": int(round_id),
        "client_id": int(client_id),
        "sample_count": int(sample_count),
        "ciphertext_hash": str(ciphertext_hash),
    }
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")


def verify(public_key, signature, message):
    valid, elapsed = verify_signature(
        public_key=public_key,
        message=message,
        signature=signature,
    )
    return valid, elapsed


def main():
    print("=" * 92)
    print("Step 5C - Real CKKS Ciphertext Digest + Real ML-DSA")
    print("=" * 92)

    # Deterministic model-update-like vector. Encryption itself is randomized.
    rng = np.random.default_rng(42)
    update_vector = rng.normal(0.0, 0.01, size=10000).astype(np.float64)

    ckks = CKKSAggregator()
    signer = MLDSAClient(CLIENT_ID)

    encrypted_chunks = ckks.encrypt_vector(update_vector)
    serialized_chunks = serialize_ciphertexts(encrypted_chunks)
    ciphertext_hash = calculate_ciphertext_hash(serialized_chunks)

    message = canonical_message(
        ROUND_ID, CLIENT_ID, SAMPLE_COUNT, ciphertext_hash
    )
    signature, signing_time = signer.sign(message)

    valid_original, verify_time = verify(
        signer.public_key, signature, message
    )

    # Tamper with one serialized ciphertext byte, then recompute the digest.
    tampered_chunks = list(serialized_chunks)
    first = bytearray(tampered_chunks[0])
    first[-1] ^= 0x01
    tampered_chunks[0] = bytes(first)
    tampered_hash = calculate_ciphertext_hash(tampered_chunks)

    tampered_message = canonical_message(
        ROUND_ID, CLIENT_ID, SAMPLE_COUNT, tampered_hash
    )
    valid_tampered, tampered_verify_time = verify(
        signer.public_key, signature, tampered_message
    )

    print(f"Plaintext vector length : {len(update_vector)}")
    print(f"CKKS ciphertext chunks  : {len(encrypted_chunks)}")
    print(f"Serialized CKKS bytes   : {sum(len(x) for x in serialized_chunks)}")
    print(f"Ciphertext digest        : {ciphertext_hash}")
    print(f"ML-DSA signature bytes   : {len(signature)}")
    print(f"ML-DSA signing time      : {signing_time:.6f} s")
    print()
    print(f"{'Case':28s} {'Expected':>10s} {'Observed':>10s} {'Verify (s)':>12s}")
    print("-" * 66)
    print(
        f"{'real_ckks_ciphertext':28s} {'VALID':>10s} "
        f"{('VALID' if valid_original else 'INVALID'):>10s} "
        f"{verify_time:12.6f}"
    )
    print(
        f"{'tampered_ckks_ciphertext':28s} {'INVALID':>10s} "
        f"{('VALID' if valid_tampered else 'INVALID'):>10s} "
        f"{tampered_verify_time:12.6f}"
    )

    print("\nChecks:")
    print(f"  Ciphertext digest changed after tampering: {ciphertext_hash != tampered_hash}")
    print(f"  Original signature valid               : {valid_original}")
    print(f"  Tampered ciphertext rejected           : {not valid_tampered}")
    print()
    print(
        "Step 5C proves that the ML-DSA signature is bound to the serialized "
        "CKKS ciphertext digest. It still does NOT prove that a server's "
        "returned aggregate was computed from exactly the authenticated "
        "ciphertexts; aggregate-result binding is the next problem."
    )


if __name__ == "__main__":
    main()

