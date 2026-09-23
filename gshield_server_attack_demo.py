"""Step 2: evaluate malicious-server aggregates with the client-side detector.

Place this file in the project root, next to:
    gshield_client_detector.py
    malicious_server_demo.py

This is a standalone experiment. It does not modify the existing FL, CKKS,
ML-DSA, or malicious-server demonstration.
"""

import numpy as np

from gshield_client_detector import GShieldClientDetector
from malicious_server_demo import weighted_average


def build_server_cases(updates, sample_counts):
    """Return the honest aggregate and the four existing malicious cases."""
    honest = weighted_average(updates, sample_counts)

    omitted = weighted_average(updates[:-1], sample_counts[:-1])
    duplicated = weighted_average(
        updates + [updates[0]],
        sample_counts + [sample_counts[0]],
    )
    wrong_weights = sum(update / len(updates) for update in updates)
    stale = np.zeros_like(honest)

    return {
        "honest": honest,
        "client_omission": omitted,
        "duplicate_inclusion": duplicated,
        "incorrect_equal_weights": wrong_weights,
        "stale_aggregate": stale,
    }


def build_safe_rounds(reference_update):
    """Create deterministic honest-like rounds for the Step-2 baseline.

    These are synthetic safe rounds used only to validate that the detector
    can score the existing malicious-server cases before integration with the
    real PathMNIST training loop.
    """
    perturbations = [
        np.array([0.0010, -0.0005]),
        np.array([-0.0008, 0.0007]),
        np.array([0.0006, 0.0004]),
        np.array([-0.0004, -0.0006]),
        np.array([0.0002, 0.0003]),
    ]
    return [reference_update + noise for noise in perturbations]


def main():
    updates = [
        np.array([0.10, -0.20]),
        np.array([0.05, 0.30]),
        np.array([-0.15, 0.10]),
        np.array([0.20, -0.05]),
        np.array([-0.05, 0.15]),
    ]
    sample_counts = [100, 120, 80, 110, 90]

    cases = build_server_cases(updates, sample_counts)
    honest = cases["honest"]

    detector = GShieldClientDetector(z_threshold=3.0, min_safe_rounds=5)

    for safe_update in build_safe_rounds(honest):
        detector.add_safe_update(safe_update)

    detector.fit()

    print("=" * 78)
    print("GShield-Inspired Client-Side Malicious Server Detection - Step 2")
    print("=" * 78)
    print(f"Safe rounds: {len(detector._safe_updates)}")
    print(f"Threshold : {detector.z_threshold:.2f}")
    print()
    print(
        f"{'Server case':26s} {'Deviation':>11s} "
        f"{'Cos-z':>9s} {'Norm-z':>9s} {'Score':>9s} {'Decision':>10s}"
    )
    print("-" * 78)

    for name, aggregate in cases.items():
        # The Step-2 toy demo treats the returned aggregate vector as the
        # server update. In the real FL integration we will use W_new - W_old.
        result = detector.evaluate(aggregate)
        deviation = float(np.linalg.norm(aggregate - honest))

        print(
            f"{name:26s} "
            f"{deviation:11.6f} "
            f"{result.cosine_z_score:9.3f} "
            f"{result.norm_z_score:9.3f} "
            f"{result.anomaly_score:9.3f} "
            f"{result.decision:>10s}"
        )

    print("-" * 78)
    print(
        "\nNote: Step 2 uses synthetic safe rounds and the existing 2-D attack "
        "demo.\nThe decisions are an experimental sanity check, not final thesis "
        "detection results.\nReal safe rounds will come from PathMNIST training "
        "in the later integration step."
    )


if __name__ == "__main__":
    main()

