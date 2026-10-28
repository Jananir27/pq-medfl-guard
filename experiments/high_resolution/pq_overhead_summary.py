"""Step 9D - Consolidate PQ-FL overhead and scalability measurements.

Uses measurements already obtained from the controlled 28x28 and
224x224 experiments. No model training or cryptographic operations
are rerun here.
"""

import csv
from pathlib import Path


def ratio(high, low):
    return high / low


def main():
    print("=" * 100)
    print("Step 9D - PQ-FL Overhead and Scalability Summary")
    print("=" * 100)

    # ------------------------------------------------------------------
    # Measurements from completed end-to-end experiments
    # ------------------------------------------------------------------

    experiments = [
        {
            "resolution": "28x28",
            "trainable_parameters": 26809,
            "federated_vector": 26809,
            "ckks_chunks_per_client": 4,
            "communication_mb": 15.747445,
            "ckks_encryption_s": 0.298732,
            "mldsa_signing_s": 0.417772,
            "mldsa_verification_s": 0.116108,
            "verifier_recompute_s": 0.066972,
        },
        {
            "resolution": "224x224",
            "trainable_parameters": 99081,
            "federated_vector": 99561,
            "ckks_chunks_per_client": 13,
            "communication_mb": 51.141970,
            "ckks_encryption_s": 0.932594,
            "mldsa_signing_s": 1.144969,
            "mldsa_verification_s": 0.115911,
            "verifier_recompute_s": 0.224858,
        },
    ]

    # ------------------------------------------------------------------
    # Display raw measurements
    # ------------------------------------------------------------------

    print()
    print(
        f"{'Resolution':<12}"
        f"{'Trainable':>12}"
        f"{'FL vector':>12}"
        f"{'Chunks':>10}"
        f"{'Comm MB':>12}"
        f"{'Encrypt(s)':>13}"
        f"{'Sign(s)':>11}"
        f"{'Verify(s)':>12}"
        f"{'Recompute(s)':>15}"
    )

    print("-" * 109)

    for row in experiments:
        print(
            f"{row['resolution']:<12}"
            f"{row['trainable_parameters']:>12,d}"
            f"{row['federated_vector']:>12,d}"
            f"{row['ckks_chunks_per_client']:>10d}"
            f"{row['communication_mb']:>12.3f}"
            f"{row['ckks_encryption_s']:>13.3f}"
            f"{row['mldsa_signing_s']:>11.3f}"
            f"{row['mldsa_verification_s']:>12.3f}"
            f"{row['verifier_recompute_s']:>15.3f}"
        )

    low = experiments[0]
    high = experiments[1]

    # ------------------------------------------------------------------
    # Scalability ratios
    # ------------------------------------------------------------------

    ratios = {
        "trainable_parameter_ratio": ratio(
            high["trainable_parameters"],
            low["trainable_parameters"],
        ),
        "federated_vector_ratio": ratio(
            high["federated_vector"],
            low["federated_vector"],
        ),
        "ckks_chunk_ratio": ratio(
            high["ckks_chunks_per_client"],
            low["ckks_chunks_per_client"],
        ),
        "communication_ratio": ratio(
            high["communication_mb"],
            low["communication_mb"],
        ),
        "encryption_time_ratio": ratio(
            high["ckks_encryption_s"],
            low["ckks_encryption_s"],
        ),
        "verification_recompute_ratio": ratio(
            high["verifier_recompute_s"],
            low["verifier_recompute_s"],
        ),
    }

    print()
    print("=" * 100)
    print("224x224 / 28x28 scalability ratios")
    print("=" * 100)

    print(
        f"Trainable parameters       : "
        f"{ratios['trainable_parameter_ratio']:.2f}x"
    )

    print(
        f"Federated vector size      : "
        f"{ratios['federated_vector_ratio']:.2f}x"
    )

    print(
        f"CKKS chunks/client         : "
        f"{ratios['ckks_chunk_ratio']:.2f}x"
    )

    print(
        f"Communication              : "
        f"{ratios['communication_ratio']:.2f}x"
    )

    print(
        f"CKKS encryption time       : "
        f"{ratios['encryption_time_ratio']:.2f}x"
    )

    print(
        f"Verifier recomputation     : "
        f"{ratios['verification_recompute_ratio']:.2f}x"
    )

    # ------------------------------------------------------------------
    # Save CSV files
    # ------------------------------------------------------------------

    results_directory = Path("results")
    results_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    raw_file = (
        results_directory
        / "pq_overhead_comparison.csv"
    )

    with raw_file.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=experiments[0].keys(),
        )

        writer.writeheader()
        writer.writerows(experiments)

    ratio_file = (
        results_directory
        / "pq_scalability_ratios.csv"
    )

    with ratio_file.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        writer.writerow([
            "metric",
            "ratio_224x224_over_28x28",
        ])

        for metric, value in ratios.items():
            writer.writerow([
                metric,
                value,
            ])

    print()
    print("=" * 100)
    print("Interpretation")
    print("=" * 100)

    print(
        "The high-resolution model increases the federated "
        "state size substantially, which increases the number "
        "of CKKS ciphertext chunks and communication volume."
    )

    print(
        "CKKS encryption and independent verifier recomputation "
        "scale approximately with the encrypted model-state size."
    )

    print(
        "ML-DSA timings should be interpreted separately from "
        "model-size scaling because signatures authenticate "
        "fixed-size transcript digests rather than every model "
        "parameter individually."
    )

    print(
        "The full system therefore trades additional communication "
        "and cryptographic computation for confidentiality, "
        "post-quantum authentication and malicious-server "
        "aggregation verification."
    )

    print()
    print(f"Raw results saved to : {raw_file}")
    print(f"Ratios saved to      : {ratio_file}")


if __name__ == "__main__":
    main()
