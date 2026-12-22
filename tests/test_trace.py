import pytest

from cachepilot.bench.trace import Request, read_trace, write_trace


def test_roundtrip(tmp_path):
    path = tmp_path / "t.csv"
    reqs = [Request(0.0, "a", 3, 1.5), Request(1.0, "b", 1, 2.0)]
    assert write_trace(path, reqs) == 2
    assert list(read_trace(path)) == reqs


def test_optional_columns_default(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("timestamp,key\n0,a\n1,b\n")
    assert list(read_trace(path)) == [Request(0.0, "a", 1, 1.0), Request(1.0, "b", 1, 1.0)]


def test_missing_required_column(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("time,key\n0,a\n")
    with pytest.raises(ValueError, match="timestamp"):
        list(read_trace(path))


def test_decreasing_timestamps_rejected(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("timestamp,key\n5,a\n4,b\n")
    with pytest.raises(ValueError, match="non-decreasing"):
        list(read_trace(path))


def test_malformed_row_reports_line_number(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("timestamp,key,size\n0,a,1\n1,b,notanint\n")
    with pytest.raises(ValueError, match=r":3:"):
        list(read_trace(path))


def test_non_positive_size_rejected(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("timestamp,key,size\n0,a,0\n")
    with pytest.raises(ValueError, match="malformed"):
        list(read_trace(path))


def test_failed_write_leaves_no_partial_file(tmp_path):
    path = tmp_path / "t.csv"

    def broken():
        yield Request(0.0, "a")
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        write_trace(path, broken())
    assert list(tmp_path.iterdir()) == []
