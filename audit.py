import hashlib
import json


def canonical_round_manifest(round_number, model_version, submissions):
    """Return deterministic public metadata for an aggregation round."""
    accepted = [
        {
            "client_id": item["client_id"],
            "number_of_samples": item["number_of_samples"],
            "ciphertext_hash": item["ciphertext_hash"],
            "submission_id": item["submission_id"],
        }
        for item in sorted(submissions, key=lambda value: value["client_id"])
    ]
    total = sum(item["number_of_samples"] for item in accepted)
    for item in accepted:
        item["fedavg_weight"] = item["number_of_samples"] / total
    return {
        "round_number": round_number,
        "model_version": model_version,
        "accepted_submissions": accepted,
    }


def manifest_hash(manifest):
    encoded = json.dumps(
        manifest, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()

