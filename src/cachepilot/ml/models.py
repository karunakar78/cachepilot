"""Candidate models, heuristic baselines and a dependency-free logistic-regression export."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

MODEL_NAMES = ("logreg", "rf", "hgb")

# Count-like features are heavy-tailed, so the linear model sees log1p of them.
_NO_LOG = frozenset({"is_first", "recent_unique_ratio", "recent_new_ratio"})

# Heuristic scorers: (feature, sign). Higher score = more likely to be reused soon.
BASELINES = {
    "recency": ("time_since_last", -1.0),  # LRU's idea: recently used comes back
    "frequency": ("total_count", 1.0),  # LFU's idea: popular comes back
}


def log_feature_indices(feature_names: Sequence[str]) -> list[int]:
    return [i for i, name in enumerate(feature_names) if name not in _NO_LOG]


def _log1p_columns(X: np.ndarray, columns: list[int]) -> np.ndarray:
    X = np.array(X, dtype=float)  # copy
    X[:, columns] = np.log1p(X[:, columns])
    return X


def make_model(name: str, feature_names: Sequence[str], seed: int = 0) -> BaseEstimator:
    """Fixed, deliberately modest hyperparameters: the goal is to compare model families
    and their inference cost, not to squeeze out the last point of AUC."""
    if name == "logreg":
        return Pipeline(
            [
                (
                    "log",
                    FunctionTransformer(
                        _log1p_columns,
                        kw_args={"columns": log_feature_indices(feature_names)},
                    ),
                ),
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000)),
            ]
        )
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=100, max_depth=12, min_samples_leaf=50, n_jobs=-1, random_state=seed
        )
    if name == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=100, max_depth=6, early_stopping=False, random_state=seed
        )
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")


def baseline_scores(name: str, X: np.ndarray, feature_names: Sequence[str]) -> np.ndarray:
    """Score rows with a no-training heuristic."""
    if name not in BASELINES:
        raise ValueError(f"unknown baseline {name!r}; choose from {tuple(BASELINES)}")
    column, sign = BASELINES[name]
    return sign * X[:, list(feature_names).index(column)]


@dataclass(frozen=True, slots=True)
class LinearScorer:
    """Logistic regression folded into one multiply-add per feature, in plain Python.

    No numpy or scikit-learn at inference time, which is what a cache fast path needs.
    """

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


def export_logreg(model: Pipeline, feature_names: Sequence[str]) -> LinearScorer:
    """Fold a fitted ``make_model("logreg", ...)`` pipeline into a :class:`LinearScorer`."""
    scaler: StandardScaler = model.named_steps["scale"]
    clf: LogisticRegression = model.named_steps["clf"]
    coef = clf.coef_[0] / scaler.scale_
    bias = float(clf.intercept_[0] - np.sum(coef * scaler.mean_))
    logged = set(log_feature_indices(feature_names))
    mask = tuple(i in logged for i in range(len(feature_names)))
    return LinearScorer(tuple(float(w) for w in coef), bias, mask)
