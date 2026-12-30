"""Convert Twitter's open-source cache traces (OSDI '20) into CachePilot's trace CSV.

Input rows (comma separated, no header)::

    timestamp,key,key_size,value_size,client_id,operation,ttl

Modelling choices, all visible in the returned :class:`ConvertSummary`:

* Only read operations (``get``/``gets``) become requests by default: a request is a lookup,
  and the simulator inserts the object itself on a miss (read-through). Writes, deletes and
  TTL expiry are not modelled, so absolute hit ratios differ from production; the comparison
  between policies is what carries over. ``ops`` can include any other operation.
* Object size is static per key: key size plus the largest value size seen for the key in the
  rows read (any operation counts; a ``get`` miss reports a value size of 0). Keys that never
  show a value size get the median size of the others.
* Cost is 1.0 for every request, so the objective is plain hit ratio.
* Timestamps are kept. A timestamp that goes backwards is raised to the running maximum.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

from cachepilot.bench.trace import Request, write_trace

OPERATIONS = (
    "get", "gets", "set", "add", "replace", "cas", "append", "prepend", "delete", "incr", "decr",
)
READ_OPERATIONS = ("get", "gets")


@dataclass(slots=True)
class ConvertSummary:
    rows_read: int = 0
    requests_written: int = 0
    unique_keys: int = 0
    malformed: int = 0
    out_of_order: int = 0
    unknown_size_keys: int = 0
    operations: Counter = field(default_factory=Counter)  # every operation seen in the input

    def lines(self) -> list[str]:
        ops = ", ".join(f"{op}={n}" for op, n in self.operations.most_common())
        return [
            f"rows read:          {self.rows_read}",
            f"requests written:   {self.requests_written}",
            f"unique keys:        {self.unique_keys}",
            f"malformed rows:     {self.malformed}",
            f"timestamps clamped: {self.out_of_order}",
            f"keys without size:  {self.unknown_size_keys} (given the median size)",
            f"operations in input: {ops}",
        ]


@dataclass(slots=True)
class _Row:
    timestamp: float
    key: str
    key_size: int
    value_size: int
    operation: str


def _parse(line: str) -> _Row | None:
    """Parse one input row; ``None`` if it is malformed. Keys may themselves contain commas."""
    try:
        timestamp_text, rest = line.rstrip("\r\n").split(",", 1)
        key, key_size, value_size, _client, operation, _ttl = rest.rsplit(",", 5)
        if not key or operation not in OPERATIONS:
            return None
        return _Row(float(timestamp_text), key, int(key_size), int(value_size), operation)
    except ValueError:
        return None


def _rows(lines: Iterable[str], summary: ConvertSummary | None) -> Iterator[_Row]:
    for line in lines:
        if not line.strip():
            continue
        row = _parse(line)
        if summary is not None:
            summary.rows_read += 1
            if row is None:
                summary.malformed += 1
            else:
                summary.operations[row.operation] += 1
        if row is not None:
            yield row


def _read_lines(path: Path, limit: int | None) -> Iterator[str]:
    with path.open(encoding="utf-8", errors="replace") as f:
        for count, line in enumerate(f):
            if limit is not None and count >= limit:
                return
            yield line


def convert_twitter(
    source: str | Path,
    destination: str | Path,
    *,
    operations: Iterable[str] = READ_OPERATIONS,
    limit: int | None = None,
    max_malformed_fraction: float = 0.01,
) -> ConvertSummary:
    """Convert the first ``limit`` rows (all if ``None``) of a Twitter trace file.

    Malformed rows are skipped and counted; more than ``max_malformed_fraction`` of them means
    the input is probably not a Twitter trace, and raises ``ValueError``.
    """
    source = Path(source)
    keep = frozenset(operations)
    unknown = keep - set(OPERATIONS)
    if unknown:
        raise ValueError(f"unknown operations {sorted(unknown)}; choose from {OPERATIONS}")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")

    # pass 1: static size per key
    summary = ConvertSummary()
    value_size: dict[str, int] = {}
    key_size: dict[str, int] = {}
    for row in _rows(_read_lines(source, limit), summary):
        key_size[row.key] = row.key_size
        if row.value_size > value_size.get(row.key, 0):
            value_size[row.key] = row.value_size
    if summary.rows_read and summary.malformed > max_malformed_fraction * summary.rows_read:
        raise ValueError(
            f"{source}: {summary.malformed} of {summary.rows_read} rows are malformed; "
            "is this a Twitter cache trace?"
        )
    known = [key_size[k] + v for k, v in value_size.items()]
    fallback = int(median(known)) if known else 1
    size = {k: max(1, key_size[k] + value_size[k]) if k in value_size else None for k in key_size}
    summary.unique_keys = len(key_size)
    summary.unknown_size_keys = sum(1 for s in size.values() if s is None)

    # pass 2: emit requests
    def requests() -> Iterator[Request]:
        latest = float("-inf")
        for row in _rows(_read_lines(source, limit), None):
            if row.operation not in keep:
                continue
            if row.timestamp < latest:
                summary.out_of_order += 1
            latest = max(latest, row.timestamp)
            yield Request(latest, row.key, size[row.key] or max(1, fallback), 1.0)

    summary.requests_written = write_trace(destination, requests())
    return summary
