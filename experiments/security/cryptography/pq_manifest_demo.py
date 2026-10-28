"""Step 5A standalone aggregation-manifest attack demo."""

from dataclasses import replace

from pq_verification.transcript import (
    AggregationManifest,
    ClientSubmissionRecord,
    verify_manifest,
)


ROUND_ID = 6
CLIENT_IDS = [1, 2, 3, 4, 5]
SAMPLE_COUNTS = {1: 17999, 2: 17999, 3: 17999, 4: 17999, 5: 18000}


def record(client_id, round_id=ROUND_ID, sample_count=None):
    if sample_count is None:
        sample_count = SAMPLE_COUNTS[client_id]

    # Placeholder ciphertext bytes for Step 5A only.
    # Step 5C will hash the actual serialized CKKS ciphertext.
    fake_ciphertext = f"round-{round_id}-client-{client_id}".encode()

    return ClientSubmissionRecord.from_ciphertext_bytes(
        round_id=round_id,
        client_id=client_id,
        sample_count=sample_count,
        ciphertext=fake_ciphertext,
    )


def make_cases():
    honest_records = [record(i) for i in CLIENT_IDS]

    omission = honest_records[:-1]
    duplication = honest_records + [honest_records[0]]

    wrong_weight = list(honest_records)
    wrong_weight[0] = replace(wrong_weight[0], sample_count=50000)

    stale_records = [record(i, round_id=ROUND_ID - 1) for i in CLIENT_IDS]

    return {
        "honest": AggregationManifest.build(ROUND_ID, honest_records),
        "client_omission": AggregationManifest.build(ROUND_ID, omission),
        "client_duplication": AggregationManifest.build(ROUND_ID, duplication),
        "wrong_weight": AggregationManifest.build(ROUND_ID, wrong_weight),
        "stale_replay": AggregationManifest.build(ROUND_ID - 1, stale_records),
    }


def main():
    print("=" * 88)
    print("Step 5A - Authenticated Aggregation Transcript Checks")
    print("=" * 88)

    for name, manifest in make_cases().items():
        result = verify_manifest(
            manifest=manifest,
            expected_round_id=ROUND_ID,
            expected_client_ids=CLIENT_IDS,
            authenticated_sample_counts=SAMPLE_COUNTS,
        )

        detail = "OK" if not result.errors else "; ".join(result.errors)
        print(f"{name:22s} -> {result.decision:6s} | {detail}")

    print("\nLIMITATION:")
    print(
        "These checks verify declared round/client/weight/digest metadata. "
        "They do NOT yet prove that the returned aggregate was mathematically "
        "computed from exactly those ciphertexts."
    )


if __name__ == "__main__":
    main()

