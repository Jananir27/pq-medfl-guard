"""Post-quantum-friendly aggregation transcript checks (Step 5A).

This module verifies aggregation METADATA only. It does not prove that the
server actually computed the returned CKKS ciphertext from the listed inputs.
"""

from dataclasses import dataclass
from hashlib import sha3_256
from typing import Iterable, Sequence


@dataclass(frozen=True)
class ClientSubmissionRecord:
    round_id: int
    client_id: int
    sample_count: int
    ciphertext_digest: str

    @classmethod
    def from_ciphertext_bytes(cls, round_id, client_id, sample_count, ciphertext):
        return cls(
            round_id=int(round_id),
            client_id=int(client_id),
            sample_count=int(sample_count),
            ciphertext_digest=sha3_256(ciphertext).hexdigest(),
        )

    def canonical_bytes(self):
        """Stable bytes that can later be signed with ML-DSA."""
        return (
            f"round={self.round_id}|client={self.client_id}|"
            f"samples={self.sample_count}|digest={self.ciphertext_digest}"
        ).encode("utf-8")


@dataclass(frozen=True)
class AggregationManifest:
    round_id: int
    records: tuple

    @classmethod
    def build(cls, round_id: int, records: Iterable[ClientSubmissionRecord]):
        return cls(round_id=int(round_id), records=tuple(records))


@dataclass(frozen=True)
class VerificationResult:
    accepted: bool
    errors: tuple

    @property
    def decision(self):
        return "ACCEPT" if self.accepted else "REJECT"


def verify_manifest(
    manifest: AggregationManifest,
    expected_round_id: int,
    expected_client_ids: Sequence[int],
    authenticated_sample_counts: dict,
) -> VerificationResult:
    errors = []

    if manifest.round_id != expected_round_id:
        errors.append(
            f"STALE_OR_WRONG_ROUND: expected {expected_round_id}, got {manifest.round_id}"
        )

    ids = [record.client_id for record in manifest.records]

    duplicates = sorted({client_id for client_id in ids if ids.count(client_id) > 1})
    if duplicates:
        errors.append(f"DUPLICATE_SUBMISSION: clients={duplicates}")

    expected = set(expected_client_ids)
    observed = set(ids)

    missing = sorted(expected - observed)
    unexpected = sorted(observed - expected)

    if missing:
        errors.append(f"MISSING_CLIENT: clients={missing}")
    if unexpected:
        errors.append(f"UNEXPECTED_CLIENT: clients={unexpected}")

    for record in manifest.records:
        if record.round_id != manifest.round_id:
            errors.append(
                f"RECORD_ROUND_MISMATCH: client={record.client_id}, "
                f"record={record.round_id}, manifest={manifest.round_id}"
            )

        expected_count = authenticated_sample_counts.get(record.client_id)
        if expected_count is not None and record.sample_count != expected_count:
            errors.append(
                f"WEIGHT_MISMATCH: client={record.client_id}, "
                f"expected={expected_count}, got={record.sample_count}"
            )

        if not record.ciphertext_digest:
            errors.append(f"MISSING_DIGEST: client={record.client_id}")

    return VerificationResult(
        accepted=(len(errors) == 0),
        errors=tuple(errors),
    )

