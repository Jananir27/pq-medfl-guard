import csv
import json
import random
import time
from pathlib import Path

import medmnist
import numpy as np
import torch
import torch.nn as nn

from medmnist import INFO
from torchvision import transforms
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import f1_score

from config import DATA_FLAG
from model_qnn import HybridQNN

from experiments.high_resolution.hqnn224_1000_validation import (
    ResidualHQNN,
)

from experiments.high_resolution.pq_pathmnist224_end_to_end_verification import (
    UntrustedAggregationRole,
    weighted_ckks_aggregate,
    verify_aggregate,
)

from src.security.ckks_utils import CKKSAggregator
from src.security.mldsa_utils import MLDSAClient
from src.security.submission import create_submission
from src.federated.model_utils import flatten_state_dict
from server import SecureAggregationServer


SEED = 42
CLIENTS = 5
TRAIN_SIZE = 1000
VAL_SIZE = 200
LOCAL_EPOCHS = 2

OUT = Path("results/high_resolution/secure_hqnn224")
RESULT_FILE = OUT / "round1_metrics.json"

if RESULT_FILE.exists():
    raise SystemExit("STOP: Round 1 metrics already exist")

OUT.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)

if DATA_FLAG != "pathmnist":
    raise SystemExit("Expected DATA_FLAG=pathmnist")

total_start = time.perf_counter()

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])

data_class = getattr(
    medmnist,
    INFO[DATA_FLAG]["python_class"],
)

kwargs = dict(
    size=224,
    mmap_mode="r",
    download=True,
    transform=transform,
)

train_dataset = data_class(split="train", **kwargs)
val_dataset = data_class(split="val", **kwargs)

rng = np.random.default_rng(SEED)

train_indices = rng.choice(
    len(train_dataset), TRAIN_SIZE, replace=False
).tolist()

val_indices = rng.choice(
    len(val_dataset), VAL_SIZE, replace=False
).tolist()

partitions = [
    x.tolist()
    for x in np.array_split(
        np.asarray(train_indices), CLIENTS
    )
]

counts = [len(x) for x in partitions]
assert counts == [200] * 5

val_loader = DataLoader(
    Subset(val_dataset, val_indices),
    batch_size=16,
    shuffle=False,
    num_workers=0,
)


def create_model():
    return ResidualHQNN(HybridQNN())


def evaluate(model):
    model.eval()
    predictions = []
    targets = []

    with torch.no_grad():
        for images, labels in val_loader:
            logits = model(images)
            predictions.extend(logits.argmax(1).tolist())
            targets.extend(labels.view(-1).long().tolist())

    acc = float(np.mean(
        np.asarray(predictions) == np.asarray(targets)
    ))

    f1 = float(f1_score(
        targets,
        predictions,
        labels=list(range(9)),
        average="macro",
        zero_division=0,
    ))

    return acc, f1


def apply_delta(model, base_state, delta):
    new_state = {}
    offset = 0

    for key, tensor in base_state.items():
        if not torch.is_floating_point(tensor):
            raise RuntimeError(
                f"Unsupported non-floating model state: {key}"
            )

        count = tensor.numel()

        piece = torch.as_tensor(
            delta[offset:offset + count].copy(),
            dtype=tensor.dtype,
        ).reshape(tensor.shape)

        new_state[key] = tensor + piece
        offset += count

    if offset != len(delta):
        raise RuntimeError("Model vector length mismatch")

    model.load_state_dict(new_state)


print("SECURE RESIDUAL HQNN-224: ONE-ROUND TEST")
print("Clients:", CLIENTS)
print("Samples/client:", counts)
print("Local epochs:", LOCAL_EPOCHS)
print("Architecture: frozen ResidualHQNN")
print("Hardware: CPU", flush=True)

global_model = create_model()

base_state = {
    k: v.detach().cpu().clone()
    for k, v in global_model.state_dict().items()
}

global_vector, _ = flatten_state_dict(base_state)

print("Trainable parameters:", sum(
    p.numel() for p in global_model.parameters()
    if p.requires_grad
))
print("Flattened vector length:", len(global_vector))

# Key owner / trusted verifier.
keygen_start = time.perf_counter()
ckks_verifier = CKKSAggregator()

signers = {
    i: MLDSAClient(i)
    for i in range(1, CLIENTS + 1)
}

auth_server = SecureAggregationServer({
    i: signer.public_key
    for i, signer in signers.items()
})

key_setup_seconds = time.perf_counter() - keygen_start

# Aggregator deliberately has no CKKS private key.
aggregation_server = UntrustedAggregationRole()

assert not hasattr(aggregation_server, "he")
assert not hasattr(
    aggregation_server, "decrypt_vector"
)

print("PASS: Aggregator has no decryption capability")

criterion = nn.CrossEntropyLoss()

plaintext_updates = []
encrypted_updates = []
accepted_counts = []

training_seconds = 0.0
encryption_seconds = 0.0
signing_seconds = 0.0
verification_seconds = 0.0
communication_bytes = 0

for client_id, indices in enumerate(partitions, 1):
    print(f"\nCLIENT {client_id}", flush=True)

    # Fresh PennyLane simulator: no deepcopy.
    local_model = create_model()
    local_model.load_state_dict(base_state)

    loader = DataLoader(
        Subset(train_dataset, indices),
        batch_size=8,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(
            SEED + 1000 + (client_id - 1)
        ),
    )

    optimizer = torch.optim.Adam(
        local_model.parameters(), lr=0.003
    )

    start = time.perf_counter()
    local_model.train()

    for _ in range(LOCAL_EPOCHS):
        for images, labels in loader:
            labels = labels.view(-1).long()

            optimizer.zero_grad()
            logits = local_model(images)
            loss = criterion(logits, labels)

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")

            loss.backward()

            qgrad = local_model.hqnn.quantum.weights.grad
            if qgrad is None:
                raise RuntimeError("Missing quantum gradient")

            optimizer.step()

    client_time = time.perf_counter() - start
    training_seconds += client_time

    local_vector, _ = flatten_state_dict(
        local_model.state_dict()
    )

    delta = local_vector - global_vector
    plaintext_updates.append(delta)

    start = time.perf_counter()
    encrypted = ckks_verifier.encrypt_vector(delta)
    encrypt_time = time.perf_counter() - start
    encryption_seconds += encrypt_time

    submission = create_submission(
        client_id=client_id,
        round_number=1,
        model_version=0,
        number_of_samples=len(indices),
        encrypted_chunks=encrypted,
        signer=signers[client_id],
    )

    signing_seconds += submission["signing_time"]

    valid, reason, elapsed = auth_server.verify_submission(
        submission,
        expected_round=1,
        expected_model_version=0,
    )

    verification_seconds += elapsed

    if not valid:
        raise RuntimeError(
            f"Client {client_id} authentication failed: {reason}"
        )

    communication_bytes += (
        sum(
            len(x)
            for x in submission["serialized_chunks"]
        )
        + len(submission["signature"])
    )

    encrypted_updates.append(
        submission["encrypted_chunks"]
    )
    accepted_counts.append(
        submission["number_of_samples"]
    )

    print(
        f"Training {client_time:.3f}s | "
        f"Encryption {encrypt_time:.3f}s | "
        f"ML-DSA: {reason} | "
        f"CKKS chunks: {len(encrypted)}",
        flush=True,
    )

# Plaintext reference using the same client updates.
start = time.perf_counter()

plaintext_delta = np.average(
    np.stack(plaintext_updates),
    axis=0,
    weights=counts,
)

plaintext_aggregation_seconds = (
    time.perf_counter() - start
)

# Keyless homomorphic aggregation.
start = time.perf_counter()

encrypted_aggregate = aggregation_server.aggregate(
    encrypted_updates,
    accepted_counts,
)

ckks_aggregation_seconds = time.perf_counter() - start

# Independently recompute expected encrypted aggregate.
start = time.perf_counter()
expected = weighted_ckks_aggregate(
    encrypted_updates, accepted_counts
)
recomputation_seconds = time.perf_counter() - start

honest_check = verify_aggregate(
    ckks_verifier,
    encrypted_aggregate,
    expected,
    len(global_vector),
)

if not honest_check["accepted"]:
    raise RuntimeError(
        "Honest aggregate failed independent verification"
    )

# Test a malicious server that omits one client.
omission = aggregation_server.aggregate(
    encrypted_updates[:-1],
    accepted_counts[:-1],
)

omission_check = verify_aggregate(
    ckks_verifier,
    omission,
    expected,
    len(global_vector),
)

if omission_check["accepted"]:
    raise RuntimeError(
        "Client omission was not detected"
    )

# Decrypt only at trusted verifier.
start = time.perf_counter()

secure_delta = ckks_verifier.decrypt_vector(
    encrypted_aggregate,
    len(global_vector),
)

decryption_seconds = time.perf_counter() - start

max_error = float(np.max(
    np.abs(secure_delta - plaintext_delta)
))

print("\nAGGREGATION COMPARISON")
print("Maximum absolute CKKS error:", max_error)
print("Honest aggregate accepted:", honest_check["accepted"])
print("Client omission rejected:", not omission_check["accepted"])

if not np.isfinite(max_error):
    raise RuntimeError("Non-finite CKKS error")

if max_error > 1e-4:
    raise RuntimeError(
        f"CKKS aggregation error too large: {max_error}"
    )

# Evaluate both aggregates on the exact same validation data.
plain_model = create_model()
apply_delta(plain_model, base_state, plaintext_delta)

secure_model = create_model()
apply_delta(secure_model, base_state, secure_delta)

plain_accuracy, plain_f1 = evaluate(plain_model)
secure_accuracy, secure_f1 = evaluate(secure_model)

metrics = {
    "clients": CLIENTS,
    "train_size": TRAIN_SIZE,
    "val_size": VAL_SIZE,
    "rounds": 1,
    "local_epochs": LOCAL_EPOCHS,
    "parameters": len(global_vector),
    "plaintext_accuracy": plain_accuracy,
    "plaintext_macro_f1": plain_f1,
    "secure_accuracy": secure_accuracy,
    "secure_macro_f1": secure_f1,
    "max_absolute_ckks_error": max_error,
    "key_setup_seconds": key_setup_seconds,
    "client_training_seconds": training_seconds,
    "plaintext_aggregation_seconds":
        plaintext_aggregation_seconds,
    "ckks_encryption_seconds": encryption_seconds,
    "mldsa_signing_seconds": signing_seconds,
    "mldsa_verification_seconds": verification_seconds,
    "ckks_aggregation_seconds": ckks_aggregation_seconds,
    "independent_recomputation_seconds":
        recomputation_seconds,
    "ckks_decryption_seconds": decryption_seconds,
    "communication_bytes": communication_bytes,
    "honest_accepted": honest_check["accepted"],
    "omission_rejected": not omission_check["accepted"],
    "total_wall_seconds": time.perf_counter() - total_start,
}

with RESULT_FILE.open("w") as f:
    json.dump(metrics, f, indent=2)

print("\nFINAL SECURE HQNN-224 ROUND 1")
print(f"Plaintext accuracy: {plain_accuracy*100:.2f}%")
print(f"Secure accuracy:    {secure_accuracy*100:.2f}%")
print(f"Plaintext macro-F1: {plain_f1:.4f}")
print(f"Secure macro-F1:    {secure_f1:.4f}")
print(f"CKKS max error:     {max_error:.8e}")

for key in [
    "key_setup_seconds",
    "client_training_seconds",
    "ckks_encryption_seconds",
    "mldsa_signing_seconds",
    "mldsa_verification_seconds",
    "ckks_aggregation_seconds",
    "independent_recomputation_seconds",
    "ckks_decryption_seconds",
    "communication_bytes",
    "total_wall_seconds",
]:
    print(f"{key}: {metrics[key]}")

print("Results:", RESULT_FILE)
print("SECURE ROUND 1 PASSED", flush=True)
