"""Demonstrate server attacks that client authentication cannot prevent."""
import numpy as np


def weighted_average(updates, sample_counts):
    total = sum(sample_counts)
    return sum(
        update * (count / total)
        for update, count in zip(updates, sample_counts)
    )


def main():
    updates = [
        np.array([0.10, -0.20]),
        np.array([0.05, 0.30]),
        np.array([-0.15, 0.10]),
        np.array([0.20, -0.05]),
        np.array([-0.05, 0.15]),
    ]
    counts = [100, 120, 80, 110, 90]
    honest = weighted_average(updates, counts)

    omitted = weighted_average(updates[:-1], counts[:-1])
    duplicated = weighted_average(updates + [updates[0]], counts + [counts[0]])
    wrong_weights = sum(update / len(updates) for update in updates)
    stale = np.zeros_like(honest)

    cases = {
        "honest": honest,
        "client_omission": omitted,
        "duplicate_inclusion": duplicated,
        "incorrect_equal_weights": wrong_weights,
        "stale_aggregate": stale,
    }
    print("ML-DSA verifies each client submission, but not server computation:\n")
    for name, value in cases.items():
        deviation = float(np.linalg.norm(value - honest))
        print(f"{name:24s} aggregate={value} deviation={deviation:.8f}")

    assert np.allclose(cases["honest"], honest)
    assert all(
        not np.allclose(value, honest)
        for name, value in cases.items() if name != "honest"
    )
    print("\nPASS: all malicious-server cases changed the expected aggregate.")
    print("These attacks require aggregation verification or client-auditable evidence.")


if __name__ == "__main__":
    main()

