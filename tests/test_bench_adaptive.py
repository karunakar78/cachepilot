import csv
import random

import pytest

from cachepilot.bench.cli import main
from cachepilot.bench.trace import Request, write_trace


@pytest.fixture
def trace_path(tmp_path):
    rng = random.Random(0)
    weights = [1 / (i + 1) for i in range(200)]
    keys = rng.choices(range(200), weights=weights, k=6000)
    path = tmp_path / "trace.csv"
    write_trace(path, [Request(float(i), f"k{k}") for i, k in enumerate(keys)])
    return path


def test_run_accepts_the_adaptive_policy(trace_path, tmp_path, capsys):
    out = tmp_path / "results.csv"
    code = main(
        ["run", "--trace", str(trace_path), "--policies", "lru", "adaptive",
         "--capacity", "20", "--out", str(out)]
    )
    assert code == 0
    with out.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["policy"] for r in rows] == ["lru", "adaptive"]
    printed = capsys.readouterr().out
    assert "adaptive @ capacity 20:" in printed and "retrains" in printed


def test_default_policies_are_still_only_the_baselines(trace_path, tmp_path):
    out = tmp_path / "results.csv"
    assert main(["run", "--trace", str(trace_path), "--capacity", "20", "--out", str(out)]) == 0
    with out.open(newline="") as f:
        assert {r["policy"] for r in csv.DictReader(f)} == {"lru", "lfu", "fifo"}


def test_missing_ml_dependencies_give_a_clear_error(trace_path, monkeypatch, capsys):
    def no_ml(feature_names):
        raise ImportError("the default trainer needs the ML dependencies")

    monkeypatch.setattr("cachepilot.policies.adaptive.logreg_trainer", no_ml)
    code = main(["run", "--trace", str(trace_path), "--policies", "adaptive", "--capacity", "20"])
    assert code == 2
    assert "ML dependencies" in capsys.readouterr().err
