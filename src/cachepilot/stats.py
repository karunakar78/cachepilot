"""Cache statistics."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(slots=True)
class CacheStats:
    """Counters describing what a cache has done since creation or the last reset."""

    hits: int = 0
    misses: int = 0
    admissions: int = 0
    rejections: int = 0
    evictions: int = 0

    @property
    def requests(self) -> int:
        return self.hits + self.misses

    @property
    def hit_ratio(self) -> float:
        return self.hits / self.requests if self.requests else 0.0

    @property
    def miss_ratio(self) -> float:
        return self.misses / self.requests if self.requests else 0.0

    def as_dict(self) -> dict[str, int | float]:
        data: dict[str, int | float] = dict(asdict(self))
        data["requests"] = self.requests
        data["hit_ratio"] = self.hit_ratio
        data["miss_ratio"] = self.miss_ratio
        return data
