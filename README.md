# CachePilot

Adaptive ML-powered caching engine: conventional cache policies (LRU, LFU, FIFO)
plus learned admission and eviction decisions, with a benchmark suite that compares
them on identical workloads.

**Status:** early development. See `docs/CachePilot_Report.md` for the full design.

## Quick start

```python
from cachepilot import LRUCache

cache = LRUCache(capacity=100)  # capacity is in weight units
cache.set("user:1", {"name": "Ada"})            # weight defaults to 1
cache.set("blob:7", b"...", weight=40)          # e.g. weight = size in bytes
cache.get("user:1")                             # value, or None on a miss
cache.stats().hit_ratio
```

## Semantics

- Capacity and weights are positive integers in the same units. Default weight 1 gives a
  classic entry-count cache.
- An object heavier than the whole cache is rejected, not admitted.
- Overwriting a key is a remove plus a fresh insert. If the overwrite is rejected, the old
  value is dropped too, so stale data is never served.
- Not thread-safe.

| Policy | Evicts | Cost |
|---|---|---|
| `LRUCache` | least recently used | O(1) |
| `FIFOCache` | oldest inserted (hits ignored) | O(1) |
| `LFUCache` | least frequently used, ties by recency | O(1), see docstring |

## Benchmarking

```bash
# generate a synthetic trace (zipf | scan | loop | bursty | shift)
uv run cachepilot-bench generate --workload zipf --objects 10000 --requests 200000 \
    --seed 1 --out traces/zipf.csv

# compare policies at several capacities (absolute, or as a fraction of unique bytes)
uv run cachepilot-bench run --trace traces/zipf.csv --capacity-frac 0.01 0.05 0.1
```

Traces are CSV with columns `timestamp,key[,size,cost]`. The simulator is read-through:
on a miss the object is immediately offered to the cache with its size as weight. Reported
metrics: hit ratio, byte hit ratio, total miss cost, evictions, and per-request latency.

## ML datasets

```bash
# features + reuse labels; horizon derived from cache capacity (5% of unique bytes here)
uv run cachepilot-ml dataset --trace traces/zipf.csv --capacity-frac 0.05 \
    --out data/zipf_5pct.csv
```

Label: *is this key requested again within H requests?* H is `capacity / mean object size`
times `--horizon-factor`. Features use only requests before the decision point (plus the
request's own size and cost). The dataset is split chronologically 60/20/20; rows whose label
window would cross a split boundary are purged, and rows near the trace end with an unknown
label are dropped.

## Model experiments

```bash
# datasets with one shared label horizon so workloads can be mixed (horizon in requests)
for w in zipf shift bursty; do
  uv run cachepilot-ml dataset --trace traces/$w.csv --horizon 500 --out data/$w.csv
done

# one workload: heuristics vs logistic regression / random forest / gradient boosting
uv run cachepilot-ml compare --dataset data/bursty.csv --out results/compare_bursty.csv

# leave-one-workload-out: how well do models transfer to a workload they never saw?
uv run cachepilot-ml transfer --datasets data/zipf.csv data/shift.csv data/bursty.csv \
    --out results/transfer.csv
```

Models are fit on the train split and compared on validation (AUC, log-loss, Brier score,
one-row and batch inference latency); the selected model, the cheapest within a small AUC
tolerance of the best, is evaluated once on test. Recency and frequency heuristics are always
reported, since a model only matters if it beats them. The logistic model also has a
dependency-free export that scores a row in about a microsecond.

## Adaptive policy

`AdaptiveCache` is an LRU cache whose admission decision comes from a reuse model that is
trained online (needs the `ml` extra):

```bash
uv run cachepilot-bench run --trace traces/shift.csv \
    --policies lru lfu fifo adaptive --capacity-frac 0.01 0.05 0.1
```

* **Model**: logistic regression on the same features as the offline datasets, retrained
  periodically on a sliding window. Labels ("reused within H requests") are delayed, so a
  request only becomes training data once its label window has passed.
* **Admission**: when full, a missed object is admitted only if its expected value
  (p(reuse) x cost / size) is at least that of the entry it would displace.
* **Safety**: it behaves exactly like LRU until a model exists, and a shadow LRU triggers a
  fallback to LRU (with exponential backoff) if the model does clearly worse.
* **Costs and limits**: about 13-24 us per request in Python (baselines ~1 us), so the hot
  path is a candidate for a C++ port. It does not fix loops larger than the cache, and with
  variable sizes it trades byte-hit ratio for hit ratio and miss cost.

## Using it in code

```python
from cachepilot import AdaptiveCache, AdaptiveConfig

cache = AdaptiveCache.from_config(1000, AdaptiveConfig())
value = cache.get(key)
if value is None:
    value = load(key)
    cache.set(key, value, weight=1, metadata={"cost": 1.0})
```

`import cachepilot` stays light: `AdaptiveCache` is loaded on first use. See
[docs/guide.md](docs/guide.md) for configuration, monitoring and limits, and `examples/`
for runnable scripts.

## Native backend

`FastAdaptiveCache` is a C++ (pybind11) implementation of the adaptive policy with identical
behaviour and about 7x lower per-request overhead. Build it with `uv sync --group native`
(needs a C++17 compiler). See [docs/guide.md](docs/guide.md#native-c-backend).

## Development

```bash
uv sync
uv run pytest
uv run ruff check .
```

## License

MIT
