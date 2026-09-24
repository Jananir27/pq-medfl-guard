"""Step 8C: controlled CKKS scale comparison for the PathMNIST-224 model size.

Compares the current 2^30 scale with candidate 2^40 while holding:
- polynomial modulus degree = 2^14
- qi_sizes = [60, 40, 40, 60]
- five client vectors
- vector length = 99,081
- sample counts
- random seed
constant.

No existing project file is modified.
"""

import time
import warnings

import numpy as np
from Pyfhel import Pyfhel


POLY_MODULUS_DEGREE = 2**14
QI_SIZES = [60, 40, 40, 60]
SCALE_BITS_TO_TEST = [30, 40]

NUM_CLIENTS = 5
VECTOR_LENGTH = 99081
SAMPLE_COUNTS = [17999, 17999, 17999, 17999, 18000]
SEED = 42


class ScaleTestCKKS:
    def __init__(self, scale_bits):
        self.scale_bits = scale_bits
        self.he = Pyfhel()

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.he.contextGen(
                scheme="CKKS",
                n=POLY_MODULUS_DEGREE,
                scale=2**scale_bits,
                qi_sizes=QI_SIZES,
            )
            self.context_warnings = [str(w.message) for w in caught]

        self.he.keyGen()
        self.slots = POLY_MODULUS_DEGREE // 2

    def encrypt_vector(self, vector):
        vector = np.asarray(vector, dtype=np.float64)
        chunks = []
        for start in range(0, len(vector), self.slots):
            chunk = vector[start:start + self.slots]
            chunks.append(self.he.encryptFrac(chunk))
        return chunks

    def aggregate_weighted(self, encrypted_updates, counts):
        total = float(sum(counts))
        result = []

        for chunk_index in range(len(encrypted_updates[0])):
            aggregate = None
            for encrypted, count in zip(encrypted_updates, counts):
                weighted = encrypted[chunk_index] * (count / total)
                aggregate = weighted if aggregate is None else aggregate + weighted
            result.append(aggregate)

        return result

    def decrypt_vector(self, encrypted_chunks, vector_length):
        values = []
        for encrypted in encrypted_chunks:
            values.extend(self.he.decryptFrac(encrypted).tolist())
        return np.asarray(values[:vector_length], dtype=np.float64)


def plaintext_weighted_fedavg(updates, counts):
    total = float(sum(counts))
    result = np.zeros_like(updates[0], dtype=np.float64)
    for update, count in zip(updates, counts):
        result += update * (count / total)
    return result


def run_case(scale_bits, updates, plaintext):
    ckks = ScaleTestCKKS(scale_bits)

    encrypted_updates = []
    serialized_bytes = 0

    start = time.perf_counter()
    for update in updates:
        encrypted = ckks.encrypt_vector(update)
        encrypted_updates.append(encrypted)
        serialized_bytes += sum(
            len(ciphertext.to_bytes())
            for ciphertext in encrypted
        )
    encryption_time = time.perf_counter() - start

    start = time.perf_counter()
    encrypted_aggregate = ckks.aggregate_weighted(
        encrypted_updates,
        SAMPLE_COUNTS,
    )
    aggregation_time = time.perf_counter() - start

    start = time.perf_counter()
    decrypted = ckks.decrypt_vector(
        encrypted_aggregate,
        VECTOR_LENGTH,
    )
    decryption_time = time.perf_counter() - start

    error = decrypted - plaintext
    abs_error = np.abs(error)

    l2_error = float(np.linalg.norm(error))
    reference_l2 = float(np.linalg.norm(plaintext))
    relative_l2 = l2_error / reference_l2 if reference_l2 else 0.0

    return {
        "scale_bits": scale_bits,
        "warning": "YES" if ckks.context_warnings else "NO",
        "warning_text": " | ".join(ckks.context_warnings) if ckks.context_warnings else "-",
        "chunks": len(encrypted_updates[0]),
        "bytes": serialized_bytes,
        "max_abs": float(np.max(abs_error)),
        "mean_abs": float(np.mean(abs_error)),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "l2": l2_error,
        "relative_l2": relative_l2,
        "encrypt_s": encryption_time,
        "aggregate_s": aggregation_time,
        "decrypt_s": decryption_time,
    }


def main():
    print("=" * 112)
    print("Step 8C - Controlled CKKS Scale Comparison: 2^30 vs 2^40")
    print("=" * 112)
    print(f"Polynomial modulus degree : {POLY_MODULUS_DEGREE}")
    print(f"qi sizes                  : {QI_SIZES}")
    print(f"Clients                   : {NUM_CLIENTS}")
    print(f"Vector length/client      : {VECTOR_LENGTH}")
    print(f"Sample counts             : {SAMPLE_COUNTS}")
    print(f"Random seed               : {SEED}")
    print()

    rng = np.random.default_rng(SEED)
    updates = [
        rng.normal(0.0, 0.01, VECTOR_LENGTH).astype(np.float64)
        for _ in range(NUM_CLIENTS)
    ]
    plaintext = plaintext_weighted_fedavg(updates, SAMPLE_COUNTS)

    results = [
        run_case(scale_bits, updates, plaintext)
        for scale_bits in SCALE_BITS_TO_TEST
    ]

    print(
        f"{'Scale':>8} {'Warn':>6} {'Chunks':>7} {'Total MB':>10} "
        f"{'Max abs err':>14} {'Rel L2 err':>14} "
        f"{'Encrypt(s)':>11} {'Agg(s)':>9} {'Decrypt(s)':>11}"
    )
    print("-" * 112)

    for r in results:
        print(
            f"2^{r['scale_bits']:<5d} "
            f"{r['warning']:>6} "
            f"{r['chunks']:7d} "
            f"{r['bytes'] / 1_000_000:10.3f} "
            f"{r['max_abs']:14.6e} "
            f"{r['relative_l2']:14.6e} "
            f"{r['encrypt_s']:11.6f} "
            f"{r['aggregate_s']:9.6f} "
            f"{r['decrypt_s']:11.6f}"
        )

    print()
    print("Detailed warnings")
    for r in results:
        print(f"  scale 2^{r['scale_bits']}: {r['warning_text']}")

    print()
    print("Detailed numerical errors")
    for r in results:
        print(
            f"  scale 2^{r['scale_bits']}: "
            f"mean_abs={r['mean_abs']:.12e}, "
            f"RMSE={r['rmse']:.12e}, "
            f"L2={r['l2']:.12e}"
        )

    print()
    print("Sanity checks")
    for r in results:
        print(
            f"  scale 2^{r['scale_bits']}: "
            f"max_abs<1e-4={r['max_abs'] < 1e-4}, "
            f"relative_L2<1e-3={r['relative_l2'] < 1e-3}"
        )

    print()
    print(
        "Interpretation rule: do not select the final parameter set from runtime alone. "
        "Prefer a configuration that is numerically accurate, compatible with the "
        "operations used by encrypted FedAvg, and can be justified by the CKKS "
        "parameter/security analysis."
    )


if __name__ == "__main__":
    main()

