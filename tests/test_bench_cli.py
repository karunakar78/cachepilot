import csv

import pytest

from cachepilot.bench.cli import main


def test_generate_then_run(tmp_path, capsys):
    trace = tmp_path / "zipf.csv"
    out = tmp_path / "results.csv"
    args = ["generate", "--workload", "zipf", "--objects", "200", "--requests", "2000"]
    assert main([*args, "--seed", "1", "--out", str(trace)]) == 0
    run_args = ["run", "--trace", str(trace), "--capacity", "20", "--capacity-frac", "0.1"]
    code = main([*run_args, "--out", str(out)])
    assert code == 0
    with out.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6  # 2 capacities x 3 policies
    assert {r["policy"] for r in rows} == {"lru", "lfu", "fifo"}
    assert "hit%" in capsys.readouterr().out


def test_run_requires_a_capacity(tmp_path):
    trace = tmp_path / "t.csv"
    trace.write_text("timestamp,key\n0,a\n")
    with pytest.raises(SystemExit) as exc:
        main(["run", "--trace", str(trace)])
    assert exc.value.code == 2


def test_bad_parameters_return_error_and_leave_no_file(tmp_path):
    out = tmp_path / "x.csv"
    code = main(
        ["generate", "--workload", "loop", "--objects", "10", "--loop-size", "50",
         "--requests", "100", "--out", str(out)]
    )
    assert code == 2
    assert not out.exists()


def test_missing_trace_file_returns_error(tmp_path):
    assert main(["run", "--trace", str(tmp_path / "nope.csv"), "--capacity", "5"]) == 2
