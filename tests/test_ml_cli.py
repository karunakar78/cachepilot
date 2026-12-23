import csv
import random

import pytest

from cachepilot.bench.trace import Request, write_trace
from cachepilot.ml.cli import main


@pytest.fixture
def trace_path(tmp_path):
    rng = random.Random(0)
    reqs = [Request(float(i), f"k{rng.randrange(80)}") for i in range(2000)]
    path = tmp_path / "trace.csv"
    write_trace(path, reqs)
    return path


SMALL = ["--windows", "5", "20", "80", "--phase-window", "25"]


def test_dataset_from_capacity_fraction(trace_path, tmp_path, capsys):
    out = tmp_path / "ds.csv"
    code = main(
        ["dataset", "--trace", str(trace_path), "--capacity-frac", "0.1", "--out", str(out), *SMALL]
    )
    assert code == 0
    with out.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows and {r["split"] for r in rows} == {"train", "val", "test"}
    assert {r["label"] for r in rows} == {"0", "1"}
    printed = capsys.readouterr().out
    assert "horizon: 8 requests" in printed
    assert "positive%" in printed


def test_explicit_horizon(trace_path, tmp_path, capsys):
    out = tmp_path / "ds.csv"
    args = ["dataset", "--trace", str(trace_path), "--horizon", "30", "--out", str(out)]
    code = main([*args, *SMALL])
    assert code == 0
    assert "horizon: 30 requests (explicit)" in capsys.readouterr().out


def test_horizon_options_are_mutually_exclusive_and_required(trace_path, tmp_path):
    out = str(tmp_path / "ds.csv")
    for extra in (["--horizon", "5", "--capacity", "10"], []):
        with pytest.raises(SystemExit) as exc:
            main(["dataset", "--trace", str(trace_path), "--out", out, *extra])
        assert exc.value.code == 2


def test_errors_return_code_2_and_leave_no_file(trace_path, tmp_path):
    out = tmp_path / "ds.csv"
    base = ["dataset", "--trace", str(trace_path), "--out", str(out)]
    assert main([*base, "--horizon", "5", "--windows", "10", "5"]) == 2  # not increasing
    assert main([*base, "--horizon", "5", "--train-frac", "0.9", "--val-frac", "0.3"]) == 2
    missing = str(tmp_path / "nope.csv")
    assert main(["dataset", "--trace", missing, "--horizon", "5", "--out", str(out)]) == 2
    assert not out.exists()
