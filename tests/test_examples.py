import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_example(name, *args):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    return subprocess.run(
        [sys.executable, str(ROOT / "examples" / name), *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=120,
    )


def test_adaptive_demo_runs_and_reports_all_policies():
    result = run_example("adaptive_demo.py", "--requests", "12000", "--objects", "800")
    assert result.returncode == 0, result.stderr
    for name in ("lru", "lfu", "adaptive"):
        assert f"  {name}" in result.stdout
    assert "retrains" in result.stdout


def test_read_through_example_runs():
    result = run_example("read_through.py")
    assert result.returncode == 0, result.stderr
    assert "hit ratio" in result.stdout and "model:" in result.stdout


def test_adaptive_demo_native_flag_matches_the_python_policy():
    import pytest

    pytest.importorskip("cachepilot_native")
    result = run_example("adaptive_demo.py", "--requests", "12000", "--objects", "800", "--native")
    assert result.returncode == 0, result.stderr
    ratios = {
        line.split()[0]: line.split("hit ratio")[1].split()[0]
        for line in result.stdout.splitlines()
        if "hit ratio" in line
    }
    assert ratios["adaptive"] == ratios["adaptive-native"]
