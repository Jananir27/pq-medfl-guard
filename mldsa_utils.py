import time

from dilithium_py.ml_dsa import ML_DSA_65


class MLDSAClient:
    def __init__(self, client_id):
        self.client_id = client_id

        keygen_start = time.perf_counter()

        self.public_key, self.private_key = (
            ML_DSA_65.keygen()
        )

        self.keygen_time = (
            time.perf_counter() - keygen_start
        )

    def sign(self, message):
        start_time = time.perf_counter()

        signature = ML_DSA_65.sign(
            self.private_key,
            message,
        )

        signing_time = (
            time.perf_counter() - start_time
        )

        return signature, signing_time


def verify_signature(
    public_key,
    message,
    signature,
):
    start_time = time.perf_counter()

    try:
        is_valid = ML_DSA_65.verify(
            public_key,
            message,
            signature,
        )
    except Exception:
        is_valid = False

    verification_time = (
        time.perf_counter() - start_time
    )

    return is_valid, verification_time
