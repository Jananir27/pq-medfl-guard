from collections import OrderedDict

import torch
from src.security.mldsa_utils import verify_signature
from src.security.submission import (
    calculate_ciphertext_hash,
    create_signed_message,
)


def weighted_fedavg(client_results):
    total_samples = sum(
        result["number_of_samples"]
        for result in client_results
    )

    first_client_parameters = client_results[0][
        "model_parameters"
    ]

    aggregated_parameters = OrderedDict()

    for parameter_name in first_client_parameters:
        aggregated_value = torch.zeros_like(
            first_client_parameters[
                parameter_name
            ],
            dtype=torch.float32,
        )

        for result in client_results:
            client_weight = (
                result["number_of_samples"]
                / total_samples
            )

            client_parameter = result[
                "model_parameters"
            ][parameter_name]

            aggregated_value += (
                client_parameter.float()
                * client_weight
            )

        aggregated_parameters[
            parameter_name
        ] = aggregated_value

    return aggregated_parameters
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
