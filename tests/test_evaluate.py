import csv
import math
import random

import pytest

from cachepilot.bench.cli import main
from cachepilot.bench.evaluate import (
    VARIANTS,
    mean_ci,
    run_evaluation,
    split_segments,
    summarize,
)
from cachepilot.bench.trace import Request, write_trace


def make_trace(n=6000, seed=0):
    rng = random.Random(seed)
    keys = rng.choices(range(300), weights=[1 / (i + 1) for i in range(300)], k=n)
    return [Request(float(i), f"k{k}", 1 + k % 4, 1.0) for i, k in enumerate(keys)]


def test_mean_ci_matches_a_hand_computation():
    mean, half = mean_ci([1.0, 2.0, 3.0])
    assert mean == 2.0
    assert half == pytest.approx(4.303 * 1.0 / math.sqrt(3))  # t(df=2) x sd / sqrt(n)
    single_mean, single_half = mean_ci([5.0])
    assert single_mean == 5.0 and math.isnan(single_half)
    assert mean_ci([2.0] * 50)[1] == 0.0


def test_split_segments_is_contiguous_and_complete():
    trace = make_trace(1003)
    parts = split_segments(trace, 4)
    assert [len(p) for p in parts] == [251, 251, 251, 250]
    assert [r for part in parts for r in part] == trace
    with pytest.raises(ValueError):
        split_segments(trace, 0)
    with pytest.raises(ValueError):
        split_segments(trace[:3], 5)


def test_run_evaluation_pairs_every_policy_with_the_baselines():
    pytest.importorskip("sklearn")
    units = [(f"t#{i}", part) for i, part in enumerate(split_segments(make_trace(), 3))]
    samples = run_evaluation(units, [0.05, 0.2], ["adaptive", "fixed-0.25"], backend="python")
    assert len(samples) == 3 * 2 * 5
    for s in samples:
        if s.policy == "lru":
            assert s.vs_lru == 0.0
        if s.policy in ("lru", "lfu", "fifo"):
            assert s.vs_best <= 1e-9
    best_baselines = [s for s in samples if s.vs_best == 0.0 and s.policy in ("lru", "lfu", "fifo")]
    assert len(best_baselines) >= 3 * 2  # one baseline is the best in every unit and capacity
    summaries = summarize(samples)
    assert len(summaries) == 2 * 5
    lru = next(s for s in summaries if s.policy == "lru")
    assert lru.vs_lru == 0.0 and lru.vs_lru_ci == 0.0 and lru.wins_vs_lru == 0
    adaptive = next(s for s in summaries if s.policy == "adaptive")
    assert adaptive.units == 3 and 0 <= adaptive.wins_vs_lru <= 3


def test_unknown_variant_is_rejected():
    with pytest.raises(ValueError, match="unknown variant"):
        run_evaluation([("t", make_trace(500))], [0.1], ["nope"])


def test_every_variant_builds_a_working_cache():
    pytest.importorskip("sklearn")
    trace = make_trace(1500)
    samples = run_evaluation([("t", trace)], [0.1], list(VARIANTS), backend="python")
    assert {s.policy for s in samples} == {"lru", "lfu", "fifo", *VARIANTS}


def test_cli_evaluate_writes_samples_and_summary(tmp_path, capsys):
    pytest.importorskip("sklearn")
    path = tmp_path / "t.csv"
    write_trace(path, make_trace())
    out, summary = tmp_path / "samples.csv", tmp_path / "summary.csv"
    code = main(["evaluate", "--trace", str(path), "--capacity-frac", "0.1", "--segments", "3",
                 "--variants", "adaptive", "--backend", "python",
                 "--out", str(out), "--summary-out", str(summary)])
    assert code == 0
    text = capsys.readouterr().out
    assert "vs_lru (95% CI)" in text and "adaptive" in text
    with out.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3 * 4 and {r["unit"] for r in rows} == {"t#1", "t#2", "t#3"}
    with summary.open(newline="") as f:
        assert [r["policy"] for r in csv.DictReader(f)] == ["lru", "lfu", "fifo", "adaptive"]
    assert main(["evaluate", "--trace", str(path), "--capacity-frac", "0.1",
                 "--segments", "0"]) == 2
