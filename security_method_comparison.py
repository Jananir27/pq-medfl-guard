"""Compare the security guarantees demonstrated by the project experiments.

This script does not rerun expensive FL or cryptographic experiments.
It consolidates experimentally observed security properties from Steps 4-8.
"""

import csv
from pathlib import Path


def main():
    print("=" * 112)
    print("Step 9C - Security Method Comparison")
    print("=" * 112)

    results = [
        {
            "method": "GShield statistical detector",
            "client_omission": "FAIL",
            "client_duplication": "FAIL",
            "wrong_weights": "FAIL",
            "stale_model": "FAIL",
            "ciphertext_tampering": "N/A",
            "guarantee": "Statistical anomaly detection only",
        },
        {
            "method": "Authenticated transcript checks",
            "client_omission": "PASS",
            "client_duplication": "PASS",
            "wrong_weights": "PASS",
            "stale_model": "PASS",
            "ciphertext_tampering": "N/A",
            "guarantee": (
                "Detects inconsistencies in declared client, round "
                "and weight metadata"
            ),
        },
        {
            "method": "ML-DSA + CKKS digest binding",
            "client_omission": "PARTIAL",
            "client_duplication": "PARTIAL",
            "wrong_weights": "PARTIAL",
            "stale_model": "PARTIAL",
            "ciphertext_tampering": "PASS",
            "guarantee": (
                "Authenticates signed metadata and binds each "
                "submission to its CKKS ciphertext"
            ),
        },
        {
            "method": "Independent CKKS recomputation",
            "client_omission": "PASS",
            "client_duplication": "PASS",
            "wrong_weights": "PASS",
            "stale_model": "PASS",
            "ciphertext_tampering": "N/A",
            "guarantee": (
                "Verifies returned aggregate against independently "
                "recomputed authenticated encrypted inputs"
            ),
        },
        {
            "method": "Full proposed pipeline",
            "client_omission": "PASS",
            "client_duplication": "PASS",
            "wrong_weights": "PASS",
            "stale_model": "PASS",
            "ciphertext_tampering": "PASS",
            "guarantee": (
                "ML-DSA authentication + ciphertext binding + "
                "transcript validation + independent CKKS verification"
            ),
        },
    ]

    columns = [
        ("method", "Method", 34),
        ("client_omission", "Omission", 10),
        ("client_duplication", "Duplicate", 10),
        ("wrong_weights", "Weights", 10),
        ("stale_model", "Stale", 10),
        ("ciphertext_tampering", "Tamper", 10),
    ]

    header = " ".join(
        f"{title:<{width}}"
        for _, title, width in columns
    )

    print()
    print(header)
    print("-" * len(header))

    for row in results:
        print(
            " ".join(
                f"{row[key]:<{width}}"
                for key, _, width in columns
            )
        )

    results_directory = Path("results")
    results_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        results_directory
        / "security_method_comparison.csv"
    )

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "method",
                "client_omission",
                "client_duplication",
                "wrong_weights",
                "stale_model",
                "ciphertext_tampering",
                "guarantee",
            ],
        )

        writer.writeheader()
        writer.writerows(results)

    print()
    print("=" * 112)
    print("Interpretation")
    print("=" * 112)

    print(
        "GShield provides statistical evidence only and produced "
        "false negatives for the tested malicious-server attacks."
    )

    print(
        "ML-DSA authenticates submissions but, by itself, does not "
        "prove that the server performed FedAvg correctly."
    )

    print(
        "Transcript validation detects inconsistencies in the "
        "declared aggregation inputs and metadata."
    )

    print(
        "Independent CKKS recomputation verifies the returned "
        "aggregate against the authenticated encrypted inputs."
    )

    print(
        "The full proposed pipeline therefore combines "
        "authentication, ciphertext integrity, transcript checking "
        "and aggregate-result verification."
    )

    print()
    print(
        "Important limitation: aggregate verification is based on "
        "redundant recomputation. It is not a zero-knowledge proof "
        "or succinct verifiable-computation protocol."
    )

    print()
    print(f"Results saved to: {output_file}")


if __name__ == "__main__":
    main()
