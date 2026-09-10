import copy
import math

import numpy as np
from Pyfhel import Pyfhel


class CKKSAggregator:
    def __init__(self):
        self.he = Pyfhel()

        self.polynomial_degree = 2**14
        self.number_of_slots = (
            self.polynomial_degree // 2
        )

        self.he.contextGen(
            scheme="CKKS",
            n=self.polynomial_degree,
            scale=2**30,
            qi_sizes=[60, 40, 40, 60],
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
