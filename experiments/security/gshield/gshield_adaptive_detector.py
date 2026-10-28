"""Step 3B: adaptive client-side malicious-server detector.

Place in the project root next to gshield_client_detector.py.

Why this version exists:
The fixed Step-3 baseline rejected later HONEST PathMNIST rounds because
legitimate FL updates drift as training converges. This detector therefore:
  1. keeps a rolling window of trusted/accepted server updates;
  2. compares a new update with recent behavior rather than an early fixed baseline;
  3. uses both update magnitude and direction;
  4. requires multiple statistical warning signals before rejecting;
  5. NEVER learns from a rejected update.

Local validation is intentionally left for the next integration step because
it requires access to each client's validation loader/model state.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np


EPS = 1e-8


@dataclass
class AdaptiveDetectionResult:
    cosine_similarity: float
    update_norm: float
    cosine_z_score: float
    norm_z_score: float
    warning_count: int
    decision: str


class AdaptiveGShieldClientDetector:
    """Rolling trusted-update detector for server-returned FL updates."""

    def __init__(
        self,
        window_size=5,
        z_threshold=3.0,
        min_safe_rounds=5,
        required_warnings=2,
    ):
        if window_size < min_safe_rounds:
            raise ValueError("window_size must be >= min_safe_rounds")
        if required_warnings not in (1, 2):
            raise ValueError("required_warnings must be 1 or 2")

        self.window_size = window_size
        self.z_threshold = z_threshold
        self.min_safe_rounds = min_safe_rounds
        self.required_warnings = required_warnings
        self._trusted_updates = deque(maxlen=window_size)

    @staticmethod
    def _as_vector(update):
        vector = np.asarray(update, dtype=np.float64).reshape(-1)
        if vector.size == 0:
            raise ValueError("update cannot be empty")
        return vector

    @staticmethod
    def _cosine(a, b):
        a_norm = np.linalg.norm(a)
        b_norm = np.linalg.norm(b)
        if a_norm < EPS or b_norm < EPS:
            return 0.0
        return float(np.dot(a, b) / (a_norm * b_norm))

    def add_safe_update(self, update):
        """Add an explicitly trusted bootstrap update."""
        self._trusted_updates.append(self._as_vector(update).copy())

    @property
    def ready(self):
        return len(self._trusted_updates) >= self.min_safe_rounds

    def _reference_statistics(self):
        if not self.ready:
            raise RuntimeError(
                f"Need at least {self.min_safe_rounds} trusted updates; "
                f"have {len(self._trusted_updates)}."
            )

        updates = list(self._trusted_updates)

        norms = np.array([np.linalg.norm(u) for u in updates], dtype=np.float64)

        # Consecutive cosine similarities describe recent direction changes.
        cosines = np.array(
            [self._cosine(updates[i - 1], updates[i])
             for i in range(1, len(updates))],
            dtype=np.float64,
        )

        norm_mean = float(norms.mean())
        norm_std = float(norms.std())
        cosine_mean = float(cosines.mean())
        cosine_std = float(cosines.std())

        return norm_mean, max(norm_std, EPS), cosine_mean, max(cosine_std, EPS)

    def evaluate(self, update, learn_if_accepted=True):
        """Evaluate a server update and optionally learn from accepted behavior."""
        candidate = self._as_vector(update)

        norm_mean, norm_std, cosine_mean, cosine_std = (
            self._reference_statistics()
        )

        previous = self._trusted_updates[-1]
        update_norm = float(np.linalg.norm(candidate))
        cosine_similarity = self._cosine(previous, candidate)

        norm_z = abs(update_norm - norm_mean) / norm_std
        cosine_z = abs(cosine_similarity - cosine_mean) / cosine_std

        # Step 3 showed that a single drifting cosine signal can reject an
        # honest round. Require corroboration from both statistical signals.
        warning_count = int(norm_z > self.z_threshold) + int(
            cosine_z > self.z_threshold
        )

        decision = (
            "REJECT"
            if warning_count >= self.required_warnings
            else "ACCEPT"
        )

        # Security rule: suspicious/rejected server output must never poison
        # the trusted rolling baseline.
        if decision == "ACCEPT" and learn_if_accepted:
            self._trusted_updates.append(candidate.copy())

        return AdaptiveDetectionResult(
            cosine_similarity=cosine_similarity,
            update_norm=update_norm,
            cosine_z_score=float(cosine_z),
            norm_z_score=float(norm_z),
            warning_count=warning_count,
            decision=decision,
        )

