"""Skip the model tests when the ML dependencies (numpy, pandas, scikit-learn) are missing."""

import importlib.util

_ML_TESTS = [
    "test_ml_models.py",
    "test_ml_evaluate.py",
    "test_ml_compare_cli.py",
    "test_adaptive.py",
    "test_bench_adaptive.py",
    "test_examples.py",
]
_REQUIRED = ("numpy", "pandas", "sklearn")

collect_ignore = (
    _ML_TESTS if any(importlib.util.find_spec(m) is None for m in _REQUIRED) else []
)
