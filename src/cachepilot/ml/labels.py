"""Reuse labels derived from future accesses in a trace.

A label describes what happens to an object *after* a decision point, so labels are the
only place where future information is allowed. Features must never use it.
"""

from __future__ import annotations

from array import array
from collections.abc import Sequence

NO_NEXT = -1
CENSORED = -1


def next_access_indices(keys: Sequence[str]) -> array:
    """For every position, the index of the next request for the same key (or NO_NEXT)."""
    nxt = array("q", [NO_NEXT]) * len(keys)
    following: dict[str, int] = {}
    for i in range(len(keys) - 1, -1, -1):
        nxt[i] = following.get(keys[i], NO_NEXT)
        following[keys[i]] = i
    return nxt


def reuse_labels(next_idx: Sequence[int], horizon: int) -> array:
    """Label each request 1 if its key is requested again within ``horizon`` requests.

    The window is the ``horizon`` requests after the decision point. Requests near the
    end of the trace whose window runs past the end, and that have no later access, are
    unknowable and get CENSORED (-1); drop them before training.
    """
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    n = len(next_idx)
    labels = array("b", [0]) * n
    for i, nxt in enumerate(next_idx):
        if nxt != NO_NEXT:
            labels[i] = 1 if nxt - i <= horizon else 0
        elif i + horizon >= n:
            labels[i] = CENSORED
    return labels
