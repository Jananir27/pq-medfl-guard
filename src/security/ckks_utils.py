import copy
import math

import numpy as np
from Pyfhel import Pyfhel
from config import CKKS_POLY_MODULUS_DEGREE, CKKS_QI_SIZES, CKKS_SCALE_BITS


class CKKSAggregator:
    def __init__(self):
        self.he = Pyfhel()

        self.polynomial_degree = CKKS_POLY_MODULUS_DEGREE
        self.number_of_slots = (
            self.polynomial_degree // 2
        )

        self.he.contextGen(
            scheme="CKKS",
            n=self.polynomial_degree,
            scale=2**CKKS_SCALE_BITS,
            qi_sizes=CKKS_QI_SIZES,
        )

        self.he.keyGen()

        print("CKKS context and keys generated.")
        print(
            f"Available slots per ciphertext: "
            f"{self.number_of_slots}"
        )

    def encrypt_vector(self, vector):
        encrypted_chunks = []

        number_of_chunks = math.ceil(
            len(vector) / self.number_of_slots
        )

        for chunk_index in range(number_of_chunks):
            start = (
                chunk_index * self.number_of_slots
            )

            end = min(
                start + self.number_of_slots,
                len(vector),
            )

            chunk = vector[start:end]

            if len(chunk) < self.number_of_slots:
                chunk = np.pad(
                    chunk,
                    (
                        0,
                        self.number_of_slots
                        - len(chunk),
                    ),
                )

            encrypted_chunk = self.he.encryptFrac(
                chunk
            )

            encrypted_chunks.append(
                encrypted_chunk
            )

        return encrypted_chunks

    def aggregate_ciphertexts(
        self,
        encrypted_client_updates,
    ):
        number_of_chunks = len(
            encrypted_client_updates[0]
        )

        encrypted_aggregate = []

        for chunk_index in range(
            number_of_chunks
        ):
            aggregated_chunk = copy.copy(
                encrypted_client_updates[0][
                    chunk_index
                ]
            )

            for client_index in range(
                1,
                len(encrypted_client_updates),
            ):
                aggregated_chunk += (
                    encrypted_client_updates[
                        client_index
                    ][chunk_index]
                )

            encrypted_aggregate.append(
                aggregated_chunk
            )

        return encrypted_aggregate

    def aggregate_weighted(self, encrypted_client_updates, sample_counts):
        """Perform weighted FedAvg on the server over ciphertexts."""
        if not encrypted_client_updates:
            raise ValueError("No encrypted client updates were accepted")
        if len(encrypted_client_updates) != len(sample_counts):
            raise ValueError("Updates and sample counts must have equal length")
        total_samples = sum(sample_counts)
        if total_samples <= 0:
            raise ValueError("Total sample count must be positive")
        encrypted_aggregate = []
        for chunk_index in range(len(encrypted_client_updates[0])):
            aggregated_chunk = None
            for encrypted_update, count in zip(encrypted_client_updates, sample_counts):
                weighted_chunk = encrypted_update[chunk_index] * (count / total_samples)
                aggregated_chunk = weighted_chunk if aggregated_chunk is None else aggregated_chunk + weighted_chunk
            encrypted_aggregate.append(aggregated_chunk)
        return encrypted_aggregate

    @staticmethod
    def serialized_size(encrypted_chunks):
        return sum(len(chunk.to_bytes()) for chunk in encrypted_chunks)

    def decrypt_vector(
        self,
        encrypted_chunks,
        original_length,
    ):
        decrypted_chunks = []

        for encrypted_chunk in encrypted_chunks:
            decrypted_chunk = self.he.decryptFrac(
                encrypted_chunk
            )

            decrypted_chunks.append(
                np.asarray(decrypted_chunk)
            )

        decrypted_vector = np.concatenate(
            decrypted_chunks
        )

        return decrypted_vector[:original_length]

