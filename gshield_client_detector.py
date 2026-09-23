"""GShield-inspired client-side detector for suspicious server model updates.

This module is intentionally standalone.  It does not change the current FL,
CKKS, or ML-DSA pipelines.  A client can use it to learn the behaviour of
trusted global-model updates during safe rounds and later score a new server
update against that baseline.

The detector is inspired by GShield's use of similarity statistics, but the
threat direction is reversed here: the client evaluates a server-returned
update rather than a server evaluating client gradients.
"""

from dataclasses import dataclass

import numpy as np


_EPSILON = 1e-12


def _as_vector(update):
    """Return *update* as a finite, one-dimensional float64 NumPy vector."""
    vector = np.asarray(update, dtype=np.float64).reshape(-1)

    if vector.size == 0:
        raise ValueError("Update vector must not be empty.")

    if not np.all(np.isfinite(vector)):
        raise ValueError("Update vector contains NaN or infinite values.")

    return vector


def cosine_similarity(first, second):
    """Compute cosine similarity, with deterministic handling of zero vectors."""
    first = _as_vector(first)
    second = _as_vector(second)

    if first.shape != second.shape:
        raise ValueError("Update vectors must have the same shape.")

    first_norm = np.linalg.norm(first)
    second_norm = np.linalg.norm(second)

    if first_norm < _EPSILON and second_norm < _EPSILON:
        return 1.0
    if first_norm < _EPSILON or second_norm < _EPSILON:
        return 0.0

    return float(np.dot(first, second) / (first_norm * second_norm))


@dataclass(frozen=True)
class DetectionResult:
    """Decision and diagnostics returned for one server update."""

    accepted: bool
    decision: str
    cosine_similarity: float
    update_norm: float
    cosine_z_score: float
    norm_z_score: float
    anomaly_score: float


class GShieldClientDetector:
    """Learn a safe-round baseline and detect anomalous server updates.

    Parameters
    ----------
    z_threshold:
        Maximum allowed standardized deviation.  The Step-1 detector uses the
        maximum of the cosine and update-norm z-scores as its anomaly score.
    min_safe_rounds:
        Number of trusted updates required before the detector can be fitted.

    Notes
    -----
    This is a GShield-inspired research adaptation, not the original GShield
    algorithm.  It is deliberately independent from the training pipeline so
    it can first be validated in isolation.
    """

    def __init__(self, z_threshold=3.0, min_safe_rounds=3):
        if z_threshold <= 0:
            raise ValueError("z_threshold must be greater than zero.")
        if min_safe_rounds < 2:
            raise ValueError("min_safe_rounds must be at least 2.")

        self.z_threshold = float(z_threshold)
        self.min_safe_rounds = int(min_safe_rounds)
        self._safe_updates = []
        self._fitted = False

    @property
    def fitted(self):
        return self._fitted

    def add_safe_update(self, update):
        """Store one trusted server update for baseline construction."""
        vector = _as_vector(update)

        if self._safe_updates and vector.shape != self._safe_updates[0].shape:
            raise ValueError("All safe updates must have the same shape.")

        self._safe_updates.append(vector.copy())

    def fit(self):
        """Fit cosine-similarity and L2-norm statistics from safe rounds."""
        if len(self._safe_updates) < self.min_safe_rounds:
            raise ValueError(
                f"At least {self.min_safe_rounds} safe updates are required; "
                f"received {len(self._safe_updates)}."
            )

        updates = np.stack(self._safe_updates)
        self.reference_update = np.mean(updates, axis=0)

        cosine_values = np.array([
            cosine_similarity(update, self.reference_update)
            for update in updates
        ])
        norm_values = np.linalg.norm(updates, axis=1)

        self.cosine_mean = float(np.mean(cosine_values))
        self.cosine_std = float(np.std(cosine_values))
        self.norm_mean = float(np.mean(norm_values))
        self.norm_std = float(np.std(norm_values))
        self._fitted = True

        return self

    @staticmethod
    def _z_score(value, mean, std):
        """Return absolute standardized distance with stable zero-variance logic."""
        difference = abs(float(value) - float(mean))

        if std < _EPSILON:
            return 0.0 if difference < _EPSILON else float("inf")

        return difference / std

    def evaluate(self, update):
        """Return ACCEPT/REJECT plus anomaly diagnostics for a server update."""
        if not self._fitted:
            raise RuntimeError("Call fit() before evaluating server updates.")

        vector = _as_vector(update)
        if vector.shape != self.reference_update.shape:
            raise ValueError("Server update has a different shape from the baseline.")

        similarity = cosine_similarity(vector, self.reference_update)
        update_norm = float(np.linalg.norm(vector))

        cosine_z = self._z_score(
            similarity,
            self.cosine_mean,
            self.cosine_std,
        )
        norm_z = self._z_score(
            update_norm,
            self.norm_mean,
            self.norm_std,
        )

        anomaly_score = max(cosine_z, norm_z)
        accepted = anomaly_score <= self.z_threshold

        return DetectionResult(
            accepted=accepted,
            decision="ACCEPT" if accepted else "REJECT",
            cosine_similarity=similarity,
            update_norm=update_norm,
            cosine_z_score=float(cosine_z),
            norm_z_score=float(norm_z),
            anomaly_score=float(anomaly_score),
        )

