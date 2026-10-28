"""Fast ML-DSA protocol tests that do not require training or Pyfhel."""
import copy

from src.security.mldsa_utils import MLDSAClient
from server import SecureAggregationServer
from src.security.submission import create_submission


class DemonstrationCiphertext:
    def __init__(self, payload):
        self.payload = payload

    def to_bytes(self):
        return self.payload


def check(name, expected, actual):
    passed = expected == actual
    print(f"{'PASS' if passed else 'FAIL'} | {name} | result={actual}")
    return passed


def main():
    signers = {i: MLDSAClient(i) for i in range(1, 6)}
    public_keys = {i: signer.public_key for i, signer in signers.items()}

    def fresh_submission(client_id=1):
        return create_submission(client_id, 1, 0, 100,
            [DemonstrationCiphertext(b"encrypted-model-update")], signers[client_id])

    outcomes = []
    server = SecureAggregationServer(public_keys)
    valid, _, _ = server.verify_submission(fresh_submission(), 1, 0)
    outcomes.append(check("valid submission accepted", True, valid))

    duplicate = fresh_submission()
    server = SecureAggregationServer(public_keys)
    server.verify_submission(duplicate, 1, 0)
    valid, _, _ = server.verify_submission(duplicate, 1, 0)
    outcomes.append(check("duplicate rejected", False, valid))

    server = SecureAggregationServer(public_keys)
    valid, _, _ = server.verify_submission(fresh_submission(), 2, 1)
    outcomes.append(check("old round rejected", False, valid))

    tampered = fresh_submission()
    tampered["serialized_chunks"][0] = b"modified-ciphertext"
    server = SecureAggregationServer(public_keys)
    valid, _, _ = server.verify_submission(tampered, 1, 0)
    outcomes.append(check("ciphertext tampering rejected", False, valid))

    metadata = copy.deepcopy(fresh_submission())
    metadata["number_of_samples"] = 999
    server = SecureAggregationServer(public_keys)
    valid, _, _ = server.verify_submission(metadata, 1, 0)
    outcomes.append(check("metadata tampering rejected", False, valid))

    wrong_registry = dict(public_keys)
    wrong_registry[1] = public_keys[2]
    server = SecureAggregationServer(wrong_registry)
    valid, _, _ = server.verify_submission(fresh_submission(), 1, 0)
    outcomes.append(check("wrong public key rejected", False, valid))

    print(f"\nSecurity tests passed: {sum(outcomes)}/{len(outcomes)}")
    raise SystemExit(0 if all(outcomes) else 1)


if __name__ == "__main__":
    main()

