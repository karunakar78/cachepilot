"""CSV access traces.

Columns: ``timestamp,key`` are required; ``size`` (int, default 1) and ``cost``
(float, default 1.0) are optional. Timestamps must be non-decreasing so that
chronological train/validation/test splits are always valid.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import NamedTuple

HEADER = ("timestamp", "key", "size", "cost")
_REQUIRED = {"timestamp", "key"}


class Request(NamedTuple):
    """One access: when, which object, its size (weight) and retrieval cost."""

    timestamp: float
    key: str
    size: int = 1
    cost: float = 1.0


def write_trace(path: str | Path, requests: Iterable[Request]) -> int:
    """Write requests to ``path`` and return how many were written.

    Writes to a temporary file first, so a failure never leaves a partial trace.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    count = 0
    try:
        with tmp.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(HEADER)
            for req in requests:
                writer.writerow(req)
                count += 1
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return count


def read_trace(path: str | Path) -> Iterator[Request]:
    """Lazily read a trace, validating columns, values and timestamp order."""
    path = Path(path)
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        missing = _REQUIRED - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing required column(s): {sorted(missing)}")
        previous = float("-inf")
        for line_no, row in enumerate(reader, start=2):
            try:
                timestamp = float(row["timestamp"])
                key = row["key"]
                if not key:
                    raise ValueError("empty key")
                size = int(row.get("size") or 1)
                cost = float(row.get("cost") or 1.0)
                if size <= 0:
                    raise ValueError("size must be positive")
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: malformed row {row!r}") from exc
            if timestamp < previous:
                raise ValueError(f"{path}:{line_no}: timestamps must be non-decreasing")
            previous = timestamp
            yield Request(timestamp, key, size, cost)
