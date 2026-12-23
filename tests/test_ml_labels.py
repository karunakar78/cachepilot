import random

import pytest

from cachepilot.ml.labels import CENSORED, NO_NEXT, next_access_indices, reuse_labels


def test_next_access_indices():
    assert list(next_access_indices(list("abac"))) == [2, NO_NEXT, NO_NEXT, NO_NEXT]
    assert list(next_access_indices([])) == []


def test_labels_hand_checked_with_wide_horizon():
    nxt = next_access_indices(list("abcab"))  # a:0->3, b:1->4, rest never reused
    assert list(reuse_labels(nxt, 3)) == [1, 1, CENSORED, CENSORED, CENSORED]


def test_labels_hand_checked_with_narrow_horizon():
    nxt = next_access_indices(list("abcab"))
    # a and b come back after 3 requests (too late), c's window is fully observed and empty,
    # the last two windows run past the end of the trace.
    assert list(reuse_labels(nxt, 2)) == [0, 0, 0, CENSORED, CENSORED]


def test_horizon_must_be_positive():
    with pytest.raises(ValueError):
        reuse_labels(next_access_indices(list("ab")), 0)


def brute_force(keys, horizon):
    out = []
    for i, key in enumerate(keys):
        if key in keys[i + 1 : i + 1 + horizon]:
            out.append(1)
        elif i + horizon < len(keys):
            out.append(0)
        else:
            out.append(CENSORED)
    return out


@pytest.mark.parametrize("horizon", [1, 3, 10, 40])
def test_labels_match_brute_force_on_random_trace(horizon):
    rng = random.Random(horizon)
    keys = [f"k{rng.randrange(25)}" for _ in range(300)]
    assert list(reuse_labels(next_access_indices(keys), horizon)) == brute_force(keys, horizon)
