import csv
import random

import pytest

from cachepilot.bench.cli import main
from cachepilot.bench.sweep import expand, label, parse_grid, run_sweep
from cachepilot.bench.trace import Request, write_trace


def test_parse_grid_types_and_product():
    grid = parse_grid(["horizon_scale=1,2.5", "admission=0,1", "eviction_sample=1,4"])
    assert grid == {
        "horizon_scale": [1.0, 2.5],
        "admission": [False, True],
        "eviction_sample": [1, 4],
    }
    configs = expand(grid)
    assert len(configs) == 8 and configs[0] == {
        "horizon_scale": 1.0, "admission": False, "eviction_sample": 1
    }
    assert label(configs[-1]) == "horizon_scale=2.5 admission=1 eviction_sample=4"
    assert expand({}) == [{}] and label({}) == "default"


@pytest.mark.parametrize(
    "items",
    [["nope=1"], ["admit_margin"], ["admit_margin="], ["admit_margin=abc"],
     ["window=5", "window=6"]],
)
def test_parse_grid_rejects_bad_entries(items):
    with pytest.raises(ValueError):
        parse_grid(items)


@pytest.fixture
def trace():
    rng = random.Random(0)
    keys = rng.choices(range(300), weights=[1 / (i + 1) for i in range(300)], k=8000)
    return [Request(float(i), f"k{k}", 1 + k % 4, 1.0) for i, k in enumerate(keys)]


def test_run_sweep_reports_baselines_and_every_configuration(trace):
    pytest.importorskip("sklearn")
    grid = parse_grid(["horizon_scale=1,2", "admit_margin=1,0.5"])
    rows = run_sweep(trace, [0.05, 0.2], grid, backend="python")
    assert len(rows) == 2 * (3 + 4)
    lru = [r for r in rows if r.config == "lru"]
    assert all(r.vs_lru == 0.0 for r in lru)
    adaptive = [r for r in rows if r.retrains is not None]
    assert len(adaptive) == 8 and all(r.result.policy == "adaptive" for r in adaptive)
    capacities = {r.capacity_fraction: r.capacity for r in rows}
    assert capacities[0.05] < capacities[0.2]


def test_cli_sweep_writes_csv(trace, tmp_path, capsys):
    pytest.importorskip("sklearn")
    path = tmp_path / "t.csv"
    write_trace(path, trace)
    out = tmp_path / "sweep.csv"
    code = main(["sweep", "--trace", str(path), "--capacity-frac", "0.1",
                 "--grid", "horizon_scale=1,3", "--backend", "python", "--out", str(out)])
    assert code == 0
    text = capsys.readouterr().out
    assert "horizon_scale=3.0" in text and "vs_lru" in text
    with out.open(newline="") as f:
        rows = list(csv.DictReader(f))
    configs = [r["config"] for r in rows]
    assert configs == ["lru", "lfu", "fifo", "horizon_scale=1.0", "horizon_scale=3.0"]
    assert main(["sweep", "--trace", str(path), "--capacity-frac", "0.1",
                 "--grid", "bogus=1"]) == 2


def test_admit_arms_are_written_with_colons():
    grid = parse_grid(["admit_arms=0.25:0.5,0.25:1"])
    assert grid == {"admit_arms": [(0.25, 0.5), (0.25, 1.0)]}
    assert label(expand(grid)[1]) == "admit_arms=0.25:1"
    with pytest.raises(ValueError):
        parse_grid(["admit_arms=0.25:x"])
