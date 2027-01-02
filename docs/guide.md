# CachePilot guide

CachePilot is a cache library with baseline policies (LRU, LFU, FIFO), a benchmark and
simulation toolkit, and `AdaptiveCache`, an LRU cache that learns which objects are worth
keeping.

## Install

```bash
uv sync                 # development setup, includes the ML dependencies
uv sync --extra ml      # library use with the adaptive policy
```

The baseline policies have no dependencies. `AdaptiveCache` needs numpy, pandas and
scikit-learn only when it trains with the default trainer.

## Quick start

```python
from cachepilot import AdaptiveCache, AdaptiveConfig

cache = AdaptiveCache.from_config(capacity=1000, config=AdaptiveConfig())

def fetch(key):
    value = cache.get(key)                 # None on a miss
    if value is None:
        value = load_from_backend(key)     # your slow call
        cache.set(key, value, weight=1, metadata={"cost": 1.0})
    return value
```

Always follow the **get, then set on a miss** pattern. The cache learns from every `get`,
and the size (`weight`) and retrieval cost (`metadata["cost"]`) are only known when you call
`set`, so it patches them into that request's features. Do not cache `None` as a value.

`weight` is in whatever unit `capacity` uses (objects, bytes, ...). `cost` is whatever it
costs you to fetch the object on a miss (latency, money). It defaults to 1.

The cache is **not thread-safe**; guard it with a lock if you share it.

## How the adaptive policy works

1. Each request updates per-object history (counts, recency, inter-arrival statistics, how
   many distinct and new objects the workload shows lately).
2. A label is "was this object requested again within `horizon` requests?" It is only known
   `horizon` requests later, so training rows are held back until their label has matured.
3. Every `retrain_every` requests a logistic regression is fitted on the last `window`
   matured rows and converted to a plain-Python scorer (about 1 microsecond per prediction).
4. When the cache is full, a missed object is **admitted** only if its expected value
   (probability of reuse x cost / size) is at least that of the entry it would displace.
5. A **shadow LRU** of the same capacity sees the same requests. If the adaptive cache is
   clearly behind it over a window, the cache falls back to plain LRU for a while and tries
   the model again later. Repeated failures lengthen the pause (exponential backoff).

Until the first model exists (`min_samples` matured rows), the cache behaves exactly like
LRU.

## Configuration

All knobs live in `AdaptiveConfig` (see its docstring for details).

| Setting | Default | Meaning |
|---|---|---|
| `horizon` | capacity | "reused soon" means within this many requests |
| `window` | 20000 | matured training rows kept for fitting |
| `retrain_every` | 10000 | requests between retrains |
| `min_samples` | 2000 | rows needed before the first model |
| `admission` | True | reject objects less valuable than the entry they displace |
| `admit_margin` | 1.0 | required value ratio; above 1 is stricter |
| `eviction_sample` | 1 | 1 = LRU victim; K picks the lowest value among K oldest |
| `guard` | True | shadow LRU with fallback |
| `guard_window` | 5000 | requests per comparison |
| `guard_margin` | 0.02 | tolerated hit-ratio shortfall |
| `guard_cooldown` | 2 | windows spent in LRU mode after a failure (doubles on repeats) |
| `max_tracked_keys` | None | bound on per-key history memory |
| `trainer` | None | custom `(rows, labels) -> scorer`; None = scikit-learn logistic regression |

**Horizon and weights**: `horizon` counts requests, but the default (the capacity) is only
right when every weight is 1. If weights are bytes, set `horizon` to roughly how many
average-sized objects fit in the cache (capacity divided by mean object size); with a
horizon far larger than the cache cycle, labels are mostly positive and the model learns
little. `cachepilot-bench run` does this automatically; `--horizon N` overrides it.

Tuning notes: smaller caches and shorter-lived popularity favour a smaller `window` and
`retrain_every`. Admission does almost all of the benefit; `eviction_sample=4` added only
about 0.1 to 0.9 points in our tests. Set `max_tracked_keys` when the key space is large.

## Monitoring

```python
cache.stats()           # hits, misses, admissions, rejections, evictions, hit_ratio
cache.adaptive_stats()  # mode (warmup/model/fallback), retrains, train_seconds,
                        # training_rows, fallbacks, tracked_keys, requests
```

Many fallbacks mean the model is not helping for your workload; use plain LRU or LFU.

## Results (synthetic workloads)

Hit ratio %, 200k requests, 10k objects, unit sizes, seed 1, capacity 5% of objects:

| Workload | LRU | LFU | Adaptive |
|---|---|---|---|
| zipf | 45.19 | 54.35 | 57.36 |
| shift | 45.45 | 24.18 | 52.30 |
| bursty | 52.98 | 43.19 | 56.08 |

Over three more seeds the gain over the best baseline was stable: about +3.0 points on
zipf, +7.0 on shift and +3.2 on bursty.

## Limitations

- **Overhead**: about 11 microseconds per request in pure Python (plus amortised
  retraining), against under 1 for LRU. The C++ backend below cuts it to about 1.5.
- **Loops larger than the cache**: every label is "not reused within the horizon", so no
  model can be trained and the cache behaves like LRU.
- **Variable sizes**: admission optimises hit ratio and total miss cost; byte-hit ratio can
  be lower than LFU's because small, expensive objects are favoured.
- **Stable popularity** (plain Zipf): the model roughly matches what a frequency heuristic
  learns; gains come mostly from shifting or bursty workloads.
- Synthetic results only so far; real traces are evaluated in a later phase.

## Native (C++) backend

`FastAdaptiveCache` makes the same decisions as `AdaptiveCache`, with feature tracking,
scoring, delayed-label bookkeeping, admission and the guard written in C++:

```python
from cachepilot import FastAdaptiveCache, AdaptiveConfig

cache = FastAdaptiveCache.from_config(1000, AdaptiveConfig())   # same arguments as AdaptiveCache
```

```bash
uv sync --group native      # builds the extension; needs a C++17 compiler
```

* **Same behaviour**: tests replay randomised operation sequences and real training runs
  against both implementations and require identical hits, rejections, evictions and model
  state. Feature rows are bit-identical.
* **Differences**: keys must be `str`; a custom `trainer` receives numpy arrays `(rows, labels)`
  instead of lists. Training itself stays in Python (scikit-learn), and its fitted weights are
  copied into the C++ scorer.
* **Speed** (shift workload, 200k requests, fixed model so training is excluded): about 1.5
  microseconds per request, against about 11 for `AdaptiveCache` and about 0.85 for plain
  LRU. Retraining adds roughly 3 microseconds per request on average at the default settings,
  and it is the same for both backends.
* Pre-trained models can be installed with `cache.set_scorer(weights, bias, log_mask)`.
* After editing the C++ sources, `uv sync --group native` rebuilds the extension. A plain
  `uv sync` removes it again; pass the group every time, or add `default-groups` under
  `[tool.uv]` in `pyproject.toml`.
* `cachepilot-bench run --policies lru adaptive adaptive-native` benchmarks both.

## Tools

```bash
uv run cachepilot-bench run --trace traces/shift.csv \
    --policies lru lfu fifo adaptive --capacity-frac 0.01 0.05 0.1
uv run python examples/adaptive_demo.py --workload bursty
uv run python examples/read_through.py
```

`cachepilot-bench` generates and replays traces; `cachepilot-ml` builds datasets and runs the
model comparison experiments.

## Admission margin

When the cache is full, a missed object is admitted only if its value (reuse probability times
cost divided by size) is at least `admit_margin` times the value of the entry it would displace.
Strict margins (1.0) win on stable popularity; looser ones (0.25) win on noisier traffic such as
the Twitter traces. By default (`admit_margin=None`) the cache chooses while running: the guard's
windows score 0.25 and 0.5 against the shadow LRU, the best one runs most of the time, and
the other is re-tried now and then (`admit_arms` changes the candidates; adding 1.0 helps on
stationary Zipf-like traffic but costs hit ratio on the real traces we tried). Pass a number to fix
the margin. The automatic choice needs the guard; with `guard=False` the margin is 1.0.
