import csv

import pytest

from cachepilot.bench.cli import main, make_cache
from cachepilot.bench.convert import convert_twitter
from cachepilot.bench.trace import read_trace

ROWS = """\
0,alpha,5,100,1,get,0
0,beta,4,0,2,get,0
1,alpha,5,0,3,get,0
1,beta,4,50,4,set,3600
2,a,b,c,3,10,5,get,0
2,gamma,5,70,6,add,60
1,beta,4,0,7,gets,0
3,alpha,5,0,8,delete,0
bad line
3,delta,5,0,9,get,0
"""


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "cluster.txt"
    path.write_text(ROWS)
    return path


def test_default_converts_reads_only_with_static_sizes(source, tmp_path):
    out = tmp_path / "out.csv"
    summary = convert_twitter(source, out, max_malformed_fraction=0.5)
    requests = list(read_trace(out))
    assert [r.key for r in requests] == ["alpha", "beta", "alpha", "a,b,c", "beta", "delta"]
    size = {r.key: r.size for r in requests}
    assert size["alpha"] == 5 + 100  # largest value size seen for the key, plus key size
    assert size["beta"] == 4 + 50  # the value size comes from a set, a get reported 0
    assert size["a,b,c"] == 3 + 10  # keys may contain commas
    assert all(r.cost == 1.0 for r in requests)
    assert summary.requests_written == 6 and summary.malformed == 1
    assert summary.operations["get"] == 5 and summary.operations["delete"] == 1


def test_unknown_size_gets_the_median_and_time_never_goes_backwards(source, tmp_path):
    out = tmp_path / "out.csv"
    summary = convert_twitter(source, out, max_malformed_fraction=0.5)
    requests = list(read_trace(out))
    delta = next(r for r in requests if r.key == "delta")
    # known sizes: alpha 105, beta 54, a,b,c 13, gamma 75 (set with value 70); median 64.5
    assert delta.size == 64
    assert summary.unknown_size_keys == 1
    stamps = [r.timestamp for r in requests]
    assert stamps == sorted(stamps)
    assert summary.out_of_order == 1  # the "1,beta,...gets" row came after timestamp 2


def test_ops_and_limit(source, tmp_path):
    out = tmp_path / "out.csv"
    convert_twitter(
        source, out, operations=["get", "gets", "set", "add", "delete"], max_malformed_fraction=0.5
    )
    assert len(list(read_trace(out))) == 9  # every parsed row; the bad line is skipped
    summary = convert_twitter(source, out, limit=3, max_malformed_fraction=0.5)
    assert summary.rows_read == 3 and summary.requests_written == 3


def test_rejects_files_that_are_not_twitter_traces(tmp_path):
    path = tmp_path / "junk.txt"
    path.write_text("not,a,trace\nreally\n" * 50)
    with pytest.raises(ValueError, match="malformed"):
        convert_twitter(path, tmp_path / "out.csv")
    with pytest.raises(ValueError, match="unknown operations"):
        convert_twitter(path, tmp_path / "out.csv", operations=["teleport"])


def test_cli_convert_then_run(source, tmp_path, capsys):
    out = tmp_path / "out.csv"
    # one malformed row in ten is over the default tolerance, so use a clean copy
    clean = tmp_path / "clean.txt"
    clean.write_text("".join(line for line in ROWS.splitlines(True) if "bad" not in line))
    assert main(["convert-twitter", "--input", str(clean), "--out", str(out)]) == 0
    assert "requests written:   6" in capsys.readouterr().out
    results = tmp_path / "results.csv"
    code = main(
        ["run", "--trace", str(out), "--policies", "lru", "lfu", "--capacity", "120",
         "--out", str(results)]
    )
    assert code == 0
    with results.open(newline="") as f:
        assert [r["policy"] for r in csv.DictReader(f)] == ["lru", "lfu"]


def test_adaptive_horizon_is_passed_through():
    pytest.importorskip("sklearn")
    cache = make_cache("adaptive", 100_000, horizon=250)
    assert cache._learner.horizon == 250
