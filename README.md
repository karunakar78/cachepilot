# CachePilot

Adaptive ML-powered caching engine: conventional cache policies (LRU, LFU, FIFO)
plus learned admission and eviction decisions, with a benchmark suite that compares
them on identical workloads.

**Status:** early development. See `docs/CachePilot_Report.md` for the full design.

## Development

```bash
uv sync            # create .venv and install dev tools
uv run pytest      # run tests
uv run ruff check .  # lint
```
