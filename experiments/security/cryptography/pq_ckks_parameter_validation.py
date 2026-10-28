"""Step 8B: validate current CKKS FedAvg numerical accuracy and overhead."""
import time
import numpy as np
from src.security.ckks_utils import CKKSAggregator
from config import CKKS_POLY_MODULUS_DEGREE, CKKS_SCALE_BITS, CKKS_QI_SIZES
from src.security.submission import serialize_ciphertexts

NUM_CLIENTS = 5
VECTOR_LENGTH = 99081
SAMPLE_COUNTS = [17999, 17999, 17999, 17999, 18000]
SEED = 42

def plaintext_weighted_fedavg(updates, counts):
    total = float(sum(counts))
    out = np.zeros_like(updates[0], dtype=np.float64)
    for update, count in zip(updates, counts):
        out += update * (count / total)
    return out

def main():
    print("=" * 96)
    print("Step 8B - CKKS Numerical Accuracy and Overhead Validation")
    print("=" * 96)
    print(f"CKKS polynomial degree : {CKKS_POLY_MODULUS_DEGREE}")
    print(f"CKKS scale bits        : {CKKS_SCALE_BITS}")
    print(f"CKKS qi sizes          : {CKKS_QI_SIZES}\n")

    rng = np.random.default_rng(SEED)
    updates = [rng.normal(0, 0.01, VECTOR_LENGTH).astype(np.float64)
               for _ in range(NUM_CLIENTS)]

    t = time.perf_counter()
    plain = plaintext_weighted_fedavg(updates, SAMPLE_COUNTS)
    plain_time = time.perf_counter() - t

    ckks = CKKSAggregator()
    encrypted_updates, total_bytes = [], 0
    t = time.perf_counter()
    for update in updates:
        enc = ckks.encrypt_vector(update)
        encrypted_updates.append(enc)
        total_bytes += sum(len(x) for x in serialize_ciphertexts(enc))
    enc_time = time.perf_counter() - t

    t = time.perf_counter()
    enc_avg = ckks.aggregate_weighted(encrypted_updates, SAMPLE_COUNTS)
    agg_time = time.perf_counter() - t

    t = time.perf_counter()
    dec = ckks.decrypt_vector(enc_avg, VECTOR_LENGTH)
    dec_time = time.perf_counter() - t

    error = dec - plain
    abs_error = np.abs(error)
    l2 = float(np.linalg.norm(error))
    ref_l2 = float(np.linalg.norm(plain))
    rel_l2 = l2 / ref_l2 if ref_l2 else 0.0
    max_abs = float(abs_error.max())
    mean_abs = float(abs_error.mean())
    rmse = float(np.sqrt(np.mean(error ** 2)))

    print("Workload")
    print(f"  clients                  : {NUM_CLIENTS}")
    print(f"  vector length/client     : {VECTOR_LENGTH}")
    print(f"  ciphertext chunks/client : {len(encrypted_updates[0])}")
    print(f"  total serialized bytes   : {total_bytes}")
    print(f"  avg bytes/client         : {total_bytes / NUM_CLIENTS:.0f}\n")

    print("Numerical comparison")
    print(f"  max absolute error       : {max_abs:.12e}")
    print(f"  mean absolute error      : {mean_abs:.12e}")
    print(f"  RMSE                     : {rmse:.12e}")
    print(f"  L2 error                 : {l2:.12e}")
    print(f"  relative L2 error        : {rel_l2:.12e}\n")

    print("Timing")
    print(f"  plaintext FedAvg         : {plain_time:.6f} s")
    print(f"  CKKS encryption total    : {enc_time:.6f} s")
    print(f"  CKKS aggregation         : {agg_time:.6f} s")
    print(f"  CKKS decryption          : {dec_time:.6f} s\n")

    print("Sanity thresholds")
    print(f"  max abs error < 1e-4     : {max_abs < 1e-4}")
    print(f"  relative L2 < 1e-3       : {rel_l2 < 1e-3}")
    print("\nRecord this baseline before changing CKKS parameters.")

if __name__ == "__main__":
    main()

