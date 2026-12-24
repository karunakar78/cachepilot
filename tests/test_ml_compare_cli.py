import csv
import random

import pytest

from cachepilot.bench.trace import Request, write_trace
from cachepilot.ml.cli import main

SMALL = ["--windows", "5", "20", "80", "--phase-window", "25"]


@pytest.fixture
def datasets(tmp_path):
    paths = []
    for name, seed in (("alpha", 1), ("beta", 2)):
        rng = random.Random(seed)
        weights = [1 / (i + 1) for i in range(100)]
        keys = rng.choices(range(100), weights=weights, k=3000)
        trace = tmp_path / f"{name}_trace.csv"
        write_trace(trace, [Request(float(i), f"k{k}") for i, k in enumerate(keys)])
        out = tmp_path / f"{name}.csv"
        args = ["dataset", "--trace", str(trace), "--horizon", "20", "--out", str(out)]
        assert main([*args, *SMALL]) == 0
        paths.append(out)
    return paths


def test_compare_prints_tables_and_writes_csv(datasets, tmp_path, capsys):
    out = tmp_path / "res" / "compare.csv"
    code = main(["compare", "--dataset", str(datasets[0]), "--models", "logreg", "hgb",
                 "--out", str(out)])
    assert code == 0
    printed = capsys.readouterr().out
    assert "validation" in printed and "selected:" in printed and "AUC lift" in printed
    with out.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert {r["split"] for r in rows} == {"val", "test"}
    assert {"logreg", "hgb", "recency", "frequency", "prior"} <= {r["name"] for r in rows}


def test_transfer_prints_gap_and_writes_csv(datasets, tmp_path, capsys):
    out = tmp_path / "transfer.csv"
    code = main(["transfer", "--datasets", *map(str, datasets), "--models", "logreg",
                 "--out", str(out)])
    assert code == 0
    assert "auc_xfer" in capsys.readouterr().out
    with out.open(newline="") as f:
        assert {r["workload"] for r in csv.DictReader(f)} == {"alpha", "beta"}


def test_errors_return_code_2(datasets, tmp_path):
    assert main(["compare", "--dataset", str(tmp_path / "missing.csv")]) == 2
    assert main(["transfer", "--datasets", str(datasets[0])]) == 2  # needs two
    clash = tmp_path / "sub"
    clash.mkdir()
    twin = clash / datasets[0].name
    twin.write_bytes(datasets[0].read_bytes())
    assert main(["transfer", "--datasets", str(datasets[0]), str(twin)]) == 2  # same stem
