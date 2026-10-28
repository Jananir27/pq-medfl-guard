from src.security.mldsa_utils import (
    MLDSAClient,
    verify_signature,
)


signer = MLDSAClient(client_id=1)

original_message = (
    b"client=1,round=1,ciphertext=abc"
)

signature, _ = signer.sign(
    original_message
)

valid, _ = verify_signature(
    signer.public_key,
    original_message,
    signature,
)

print(
    "Original message accepted:",
    valid,
)

modified_message = (
    b"client=1,round=1,ciphertext=xyz"
)

valid, _ = verify_signature(
    signer.public_key,
    modified_message,
    signature,
)

print(
    "Modified message accepted:",
    valid,
)
