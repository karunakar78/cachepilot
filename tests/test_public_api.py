import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import cachepilot
from cachepilot.ml.scorer import LinearScorer

SRC = str(Path(__file__).resolve().parents[1] / "src")


def never_train(rows, labels):  # pragma: no cover - must not be called
    raise AssertionError("trainer should not run")


def run_python(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": SRC, "PATH": ""},
        check=False,
    )


def test_importing_the_package_does_not_load_the_adaptive_policy_or_ml_libraries():
    result = run_python(
        """
        import sys
        import cachepilot
        loaded = [m for m in ("cachepilot.policies.adaptive", "numpy", "sklearn", "pandas")
                  if m in sys.modules]
        print(loaded)
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_adaptive_names_resolve_lazily_to_the_real_objects():
    from cachepilot.policies import adaptive

    assert cachepilot.AdaptiveCache is adaptive.AdaptiveCache
    assert cachepilot.AdaptiveConfig is adaptive.AdaptiveConfig
    result = run_python("from cachepilot import AdaptiveCache, AdaptiveConfig; print('ok')")
    assert result.returncode == 0 and result.stdout.strip() == "ok", result.stderr


def test_unknown_attribute_raises_attribute_error():
    with pytest.raises(AttributeError, match="no attribute 'Nope'"):
        cachepilot.Nope  # noqa: B018


def test_dir_and_all_list_the_lazy_names():
    assert {"AdaptiveCache", "AdaptiveConfig"} <= set(dir(cachepilot))
    assert {"AdaptiveCache", "AdaptiveConfig", "LRUCache"} <= set(cachepilot.__all__)


def test_from_config_applies_every_field():
    config = cachepilot.AdaptiveConfig(
        horizon=77,
        window=1234,
        retrain_every=321,
        min_samples=55,
        trainer=never_train,
        admission=False,
        admit_margin=1.5,
        eviction_sample=3,
        guard=False,
        guard_window=111,
        guard_margin=0.1,
        guard_cooldown=4,
        max_tracked_keys=99,
    )
    cache = cachepilot.AdaptiveCache.from_config(10, config)
    assert cache.capacity == 10
    assert cache._learner.horizon == 77
    assert cache._learner._buffer.maxlen == 1234
    assert cache._learner.retrain_every == 321 and cache._learner.min_samples == 55
    assert cache._admission is False and cache._admit_margin == 1.5 and cache._sample == 3
    assert cache._shadow is None
    assert cache._guard_window == 111 and cache._guard_margin == 0.1
    assert cache._guard_cooldown == 4
    assert cache._tracker._max_keys == 99


def test_from_config_defaults_match_the_constructor_defaults():
    pytest.importorskip("sklearn")
    from_config = cachepilot.AdaptiveCache.from_config(10)
    direct = cachepilot.AdaptiveCache(10)
    assert from_config._learner.horizon == direct._learner.horizon == 10
    assert from_config._sample == direct._sample == 1
    assert (from_config._shadow is None) == (direct._shadow is None)


def test_config_is_immutable_and_validated_by_the_cache():
    config = cachepilot.AdaptiveConfig(trainer=never_train)
    with pytest.raises(AttributeError):
        config.window = 5  # type: ignore[misc]
    bad = cachepilot.AdaptiveConfig(trainer=never_train, eviction_sample=0)
    with pytest.raises(ValueError):
        cachepilot.AdaptiveCache.from_config(5, bad)


def test_scorer_is_usable_without_ml_libraries():
    scorer = LinearScorer((0.0,), 0.0, (False,))
    assert scorer.predict_proba([1.0]) == 0.5
