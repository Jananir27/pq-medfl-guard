class SecureAggregationServer:
    def __init__(self, client_public_keys):
        self.client_public_keys = (
            client_public_keys
        )

        self.accepted_submissions = set()

    def verify_submission(
        self,
        submission,
        expected_round,
        expected_model_version,
    ):
        client_id = submission["client_id"]

        if client_id not in self.client_public_keys:
            return False, "Unknown client", 0.0

        if (
            submission["round_number"]
            != expected_round
        ):
            return False, "Invalid round", 0.0

        if (
            submission["model_version"]
            != expected_model_version
        ):
            return False, "Invalid model version", 0.0

        submission_key = (
            client_id,
            expected_round,
            submission["submission_id"],
        )

        if submission_key in self.accepted_submissions:
            return False, "Duplicate submission", 0.0

        recalculated_hash = (
            calculate_ciphertext_hash(
                submission["serialized_chunks"]
            )
        )

        if (
            recalculated_hash
            != submission["ciphertext_hash"]
        ):
            return False, "Ciphertext modified", 0.0

        expected_message = create_signed_message(
            client_id=client_id,
            round_number=submission[
                "round_number"
            ],
            model_version=submission[
                "model_version"
            ],
            number_of_samples=submission[
                "number_of_samples"
            ],
            ciphertext_hash=submission[
                "ciphertext_hash"
            ],
            submission_id=submission[
                "submission_id"
            ],
        )

        if (
            expected_message
            != submission["signed_message"]
        ):
            return False, "Metadata modified", 0.0

        valid, verification_time = (
            verify_signature(
                public_key=(
                    self.client_public_keys[
                        client_id
                    ]
                ),
                message=expected_message,
                signature=submission["signature"],
            )
        )

        if not valid:
            return (
                False,
                "Invalid ML-DSA signature",
                verification_time,
            )

        self.accepted_submissions.add(
            submission_key
        )

        return (
            True,
            "Submission accepted",
            verification_time,
        )

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

device = torch.device("cpu")

client_loaders, test_loader = create_data_loaders()

clients = [
    FLClient(
        client_id=client_id,
        train_loader=client_loaders[
            client_id - 1
        ],
    )
    for client_id in range(
        1,
        NUM_CLIENTS + 1,
    )
]

signers = {
    client_id: MLDSAClient(client_id)
    for client_id in range(
        1,
        NUM_CLIENTS + 1,
    )
}

public_key_registry = {
    client_id: signer.public_key
    for client_id, signer in signers.items()
}

secure_server = SecureAggregationServer(
    public_key_registry
)

ckks = CKKSAggregator()
global_model = MedicalCNN().to(device)

submission = create_submission(
    client_id=result["client_id"],
    round_number=round_number,
    model_version=round_number - 1,
    number_of_samples=(
        result["number_of_samples"]
    ),
    encrypted_chunks=encrypted_update,
    signer=signers[result["client_id"]],
)

valid, reason, verification_time = (
    secure_server.verify_submission(
        submission=submission,
        expected_round=round_number,
        expected_model_version=(
            round_number - 1
        ),
    )
)

print(
    f"Client {result['client_id']}: "
    f"signature valid={valid}, "
    f"reason={reason}, "
    f"signing="
    f"{submission['signing_time']:.6f}s, "
    f"verification="
    f"{verification_time:.6f}s"
)

if valid:
    encrypted_client_updates.append(
        submission["encrypted_chunks"]
    )
