from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default, cast=str):
    v = os.getenv(name)
    return default if v is None or v == "" else cast(v)


@dataclass(frozen=True)
class Settings:
    index_path: str = field(default_factory=lambda: _env("FINRAG_INDEX_PATH", "artifacts/index.pkl"))
    corpus: str = field(default_factory=lambda: _env("FINRAG_CORPUS", "data/sample/docs"))
    redis_url: str | None = field(default_factory=lambda: _env("REDIS_URL", None))
    cache_ttl_s: int = field(default_factory=lambda: _env("FINRAG_CACHE_TTL_S", 3600, int))
    rate_limit_per_min: int = field(default_factory=lambda: _env("FINRAG_RATE_LIMIT_PER_MIN", 60, int))
    rate_limit_burst: int = field(default_factory=lambda: _env("FINRAG_RATE_LIMIT_BURST", 20, int))
    max_inflight_llm: int = field(default_factory=lambda: _env("FINRAG_MAX_INFLIGHT_LLM", 64, int))
    max_queue_wait_s: float = field(default_factory=lambda: _env("FINRAG_MAX_QUEUE_WAIT_S", 2.0, float))
    request_timeout_s: float = field(default_factory=lambda: _env("FINRAG_REQUEST_TIMEOUT_S", 30.0, float))
