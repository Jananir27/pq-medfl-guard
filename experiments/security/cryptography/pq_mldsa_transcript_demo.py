"""Step 5B: bind aggregation transcript records to the project's REAL ML-DSA.

Uses the existing:
    mldsa_utils.MLDSAClient
    mldsa_utils.verify_signature

This step signs ClientSubmissionRecord.canonical_bytes() and demonstrates that
tampering with round/client/sample-count/ciphertext-digest invalidates the
ML-DSA signature.

It does NOT yet use actual CKKS ciphertext bytes; that is Step 5C.
"""

from dataclasses import replace

from src.security.mldsa_utils import MLDSAClient, verify_signature
from pq_verification.transcript import ClientSubmissionRecord


ROUND_ID = 6
CLIENT_ID = 1
SAMPLE_COUNT = 17999


def make_record():
    # Placeholder only for Step 5B. Step 5C will hash serialized CKKS ciphertext.
    ciphertext = b"step-5b-placeholder-ckks-ciphertext"

    return ClientSubmissionRecord.from_ciphertext_bytes(
        round_id=ROUND_ID,
        client_id=CLIENT_ID,
        sample_count=SAMPLE_COUNT,
        ciphertext=ciphertext,
    )


def verify_case(public_key, signed_record, signature, candidate_record):
    """Verify the original signature against a candidate record."""
    valid, elapsed = verify_signature(
        public_key=public_key,
        message=candidate_record.canonical_bytes(),
        signature=signature,
    )
    return valid, elapsed


def main():
    print("=" * 92)
    print("Step 5B - Real ML-DSA Authentication of Aggregation Transcript")
    print("=" * 92)

    signer = MLDSAClient(CLIENT_ID)
    original = make_record()

    signature, signing_time = signer.sign(original.canonical_bytes())

    print(f"Client ID       : {CLIENT_ID}")
    print(f"ML-DSA keygen   : {signer.keygen_time:.6f} s")
    print(f"ML-DSA signing  : {signing_time:.6f} s")
    print(f"Signature bytes : {len(signature)}")
    print()

    cases = {
        "original_record": original,
        "tampered_round": replace(original, round_id=ROUND_ID + 1),
        "tampered_client": replace(original, client_id=CLIENT_ID + 1),
        "tampered_samples": replace(original, sample_count=50000),
        "tampered_digest": replace(
            original,
            ciphertext_digest=("0" * len(original.ciphertext_digest)),
        ),
    }

    print(
        f"{'Case':22s} {'Expected':>10s} "
        f"{'ML-DSA verify':>15s} {'Time (s)':>12s}"
    )
    print("-" * 64)

    for name, candidate in cases.items():
        valid, elapsed = verify_case(
            signer.public_key,
            original,
            signature,
            candidate,
        )

        expected = "VALID" if name == "original_record" else "INVALID"
        observed = "VALID" if valid else "INVALID"

        print(
            f"{name:22s} {expected:>10s} "
            f"{observed:>15s} {elapsed:12.6f}"
        )

    print("\nExpected security property:")
    print("  Original signed record  -> VALID")
    print("  Any signed-field change -> INVALID")
    print()
    print(
        "Step 5B authenticates transcript metadata with the project's existing "
        "ML-DSA-65 implementation. Step 5C will replace the placeholder bytes "
        "with the actual serialized CKKS ciphertext digest."
    )


if __name__ == "__main__":
    main()

