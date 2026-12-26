"""Online learning with delayed labels.

A request's label ("is this key requested again within ``horizon`` requests?") is only
known ``horizon`` requests later. The learner therefore holds each request's feature row
until its label has matured, and only matured rows reach the training buffer. Training on
rows as they resolve would over-represent positives, which resolve early.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Sequence

from cachepilot.ml.scorer import LinearScorer

Trainer = Callable[[list[list[float]], list[int]], LinearScorer]


def logreg_trainer(feature_names: Sequence[str]) -> Trainer:
    """Default trainer: scikit-learn logistic regression, exported to a plain-Python scorer."""
    try:
        import numpy as np

        from cachepilot.ml.models import export_logreg, make_model
    except ImportError as exc:
        raise ImportError(
            "the default trainer needs the ML dependencies (numpy, pandas, scikit-learn): "
            "install cachepilot with its 'ml' extra, or pass your own trainer"
        ) from exc

    def train(rows: list[list[float]], labels: list[int]) -> LinearScorer:
        model = make_model("logreg", feature_names)
        model.fit(np.asarray(rows, dtype=float), np.asarray(labels))
        return export_logreg(model, feature_names)

    return train


class _Record:
    __slots__ = ("key", "label", "row", "t")

    def __init__(self, t: int, key: str, row: list[float]) -> None:
        self.t = t
        self.key = key
        self.row = row  # kept as the caller's list, so size and cost can be patched in later
        self.label = 0


class OnlineLearner:
    """Collects (features, label) pairs as labels mature and retrains periodically."""

    def __init__(
        self,
        horizon: int,
        trainer: Trainer,
        *,
        window: int = 20_000,
        retrain_every: int = 10_000,
        min_samples: int = 2_000,
    ) -> None:
        if min(horizon, window, retrain_every, min_samples) <= 0:
            raise ValueError("horizon, window, retrain_every and min_samples must be positive")
        self.horizon = horizon
        self.retrain_every = retrain_every
        self.min_samples = min_samples
        self._trainer = trainer
        self._pending: deque[_Record] = deque()  # oldest first, labels not yet final
        self._open: dict[str, _Record] = {}  # newest unresolved record per key
        self._buffer: deque[tuple[list[float], int]] = deque(maxlen=window)
        self._last_train: int | None = None
        self.scorer: LinearScorer | None = None
        self.retrains = 0
        self.train_seconds = 0.0

    @property
    def buffered(self) -> int:
        """Number of matured training rows currently held."""
        return len(self._buffer)

    def matured(self) -> list[tuple[list[float], int]]:
        return list(self._buffer)

    def observe(self, t: int, key: str, row: list[float]) -> None:
        """Register request ``t``. Call exactly once per request, in order."""
        horizon = self.horizon
        pending = self._pending
        while pending and pending[0].t + horizon < t:  # its whole label window has passed
            record = pending.popleft()
            if self._open.get(record.key) is record:
                del self._open[record.key]
            self._buffer.append((record.row, record.label))
        previous = self._open.get(key)
        if previous is not None:
            previous.label = 1  # older records matured above, so previous.t + horizon >= t
        record = _Record(t, key, row)
        pending.append(record)
        self._open[key] = record

    def maybe_retrain(self, t: int) -> bool:
        """Retrain if enough matured data exists and the interval has elapsed."""
        if len(self._buffer) < self.min_samples:
            return False
        if self._last_train is not None and t - self._last_train < self.retrain_every:
            return False
        self._last_train = t
        labels = [label for _, label in self._buffer]
        positives = sum(labels)
        if positives == 0 or positives == len(labels):
            return False  # a single class: nothing to learn yet
        rows = [row for row, _ in self._buffer]
        start = time.perf_counter()
        self.scorer = self._trainer(rows, labels)
        self.train_seconds += time.perf_counter() - start
        self.retrains += 1
        return True
