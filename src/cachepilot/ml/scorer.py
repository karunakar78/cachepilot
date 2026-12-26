"""Dependency-free scoring, so the live cache never needs numpy or scikit-learn to predict."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LinearScorer:
    """Logistic regression folded into one multiply-add per feature, in plain Python."""

    weights: tuple[float, ...]
    bias: float
    log_mask: tuple[bool, ...]

    def predict_proba(self, row: Sequence[float]) -> float:
        z = self.bias
        for value, weight, use_log in zip(row, self.weights, self.log_mask, strict=True):
            z += weight * (math.log1p(value) if use_log else value)
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        e = math.exp(z)
        return e / (1.0 + e)
