import csv
import random

import pytest

pytest.importorskip("cachepilot_native")

from cachepilot.bench.cli import main  # noqa: E402
from cachepilot.bench.trace import Request, write_trace  # noqa: E402


def test_cli_runs_the_native_policy_and_matches_the_python_one(tmp_path, capsys):
    rng = random.Random(0)
    keys = rng.choices(range(200), weights=[1 / (i + 1) for i in range(200)], k=6000)
    trace = tmp_path / "trace.csv"
    write_trace(trace, [Request(float(i), f"k{k}") for i, k in enumerate(keys)])
    out = tmp_path / "results.csv"
    code = main(
        ["run", "--trace", str(trace), "--policies", "adaptive", "adaptive-native",
         "--capacity", "20", "--out", str(out)]
    )
    assert code == 0
    with out.open(newline="") as f:
        rows = {r["policy"]: r for r in csv.DictReader(f)}
    assert rows["adaptive"]["hit_ratio"] == rows["adaptive-native"]["hit_ratio"]
    assert "adaptive-native @ capacity 20:" in capsys.readouterr().out
