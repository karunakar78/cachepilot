"""Prediction-quality metrics.

AUC measures ranking (what eviction and admission need); log-loss and Brier score measure
probability quality (what matters once scores are combined with object size and cost).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

NAN = float("nan")


@dataclass(frozen=True, slots=True)
class Metrics:
    auc: float = NAN
    logloss: float = NAN
    brier: float = NAN


def summarize(y: np.ndarray, scores: np.ndarray, *, probabilistic: bool) -> Metrics:
    """Metrics for ``scores`` against labels ``y``.

    Ranking-only scores (heuristics) get AUC only. A single-class ``y`` makes AUC undefined
    and is reported as NaN.
    """
    auc = float(roc_auc_score(y, scores)) if len(np.unique(y)) > 1 else NAN
    if not probabilistic:
        return Metrics(auc=auc)
    p = np.clip(scores, 1e-15, 1 - 1e-15)
    return Metrics(
        auc=auc,
        logloss=float(log_loss(y, p, labels=[0, 1])),
        brier=float(brier_score_loss(y, p)),
    )


def is_nan(value: float) -> bool:
    return math.isnan(value)
