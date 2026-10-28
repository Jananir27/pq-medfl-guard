import hashlib
import json


def serialize_ciphertexts(encrypted_chunks):
    serialized_chunks = []

    for ciphertext in encrypted_chunks:
        serialized_chunks.append(
            ciphertext.to_bytes()
        )

    return serialized_chunks


def calculate_ciphertext_hash(
    serialized_chunks,
):
    digest = hashlib.sha256()

    for chunk in serialized_chunks:
        digest.update(
            len(chunk).to_bytes(
                length=8,
                byteorder="big",
            )
        )

        digest.update(chunk)

    return digest.hexdigest()


def create_signed_message(
    client_id,
    round_number,
    model_version,
    number_of_samples,
    ciphertext_hash,
    submission_id,
):
    message_data = {
        "client_id": client_id,
        "round_number": round_number,
        "model_version": model_version,
        "number_of_samples": number_of_samples,
        "ciphertext_hash": ciphertext_hash,
        "submission_id": submission_id,
    }

    canonical_json = json.dumps(
        message_data,
        sort_keys=True,
        separators=(",", ":"),
    )

    return canonical_json.encode("utf-8")


def create_submission(
    client_id,
    round_number,
    model_version,
    number_of_samples,
    encrypted_chunks,
    signer,
):
    serialized_chunks = serialize_ciphertexts(
        encrypted_chunks
    )

    ciphertext_hash = calculate_ciphertext_hash(
        serialized_chunks
    )

    submission_id = (
        f"client-{client_id}-"
        f"round-{round_number}-"
        f"model-{model_version}"
    )

    signed_message = create_signed_message(
        client_id=client_id,
        round_number=round_number,
        model_version=model_version,
        number_of_samples=number_of_samples,
        ciphertext_hash=ciphertext_hash,
        submission_id=submission_id,
    )

    signature, signing_time = signer.sign(
        signed_message
    )

    return {
        "client_id": client_id,
        "round_number": round_number,
        "model_version": model_version,
        "number_of_samples": number_of_samples,
        "submission_id": submission_id,
        "ciphertext_hash": ciphertext_hash,
        "encrypted_chunks": encrypted_chunks,
        "serialized_chunks": serialized_chunks,
        "signed_message": signed_message,
        "signature": signature,
        "signing_time": signing_time,
    }
