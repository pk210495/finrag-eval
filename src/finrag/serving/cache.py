"""Two-tier answer cache: in-process LRU (L1) in front of shared Redis (L2).

Financial Q&A traffic is heavily skewed (the same few questions about results day,
guidance and dividends), so even an exact-match cache absorbs a large share of load.
Keys include the index version, so publishing a new index invalidates old answers
without a flush.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import OrderedDict

log = logging.getLogger(__name__)


def normalize(question: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s%.]", "", question.lower())).strip()


def cache_key(question: str, mode: str, index_version: str) -> str:
    h = hashlib.sha256(f"{index_version}|{mode}|{normalize(question)}".encode()).hexdigest()[:32]
    return f"finrag:ans:{h}"


class LRU:
    def __init__(self, maxsize: int = 10_000):
        self.maxsize = maxsize
        self.data: OrderedDict[str, str] = OrderedDict()

    def get(self, k: str) -> str | None:
        if k in self.data:
            self.data.move_to_end(k)
            return self.data[k]
        return None

    def set(self, k: str, v: str) -> None:
        self.data[k] = v
        self.data.move_to_end(k)
        if len(self.data) > self.maxsize:
            self.data.popitem(last=False)


class AnswerCache:
    def __init__(self, redis=None, ttl_s: int = 3600, l1_size: int = 10_000):
        self.redis = redis
        self.ttl_s = ttl_s
        self.l1 = LRU(l1_size)

    async def get(self, key: str) -> dict | None:
        if (v := self.l1.get(key)) is not None:
            return {**json.loads(v), "cache": "l1"}
        if self.redis is not None:
            try:
                v = await self.redis.get(key)
            except Exception as e:  # cache is an optimization: never fail the request on it
                log.warning("redis get failed: %s", e)
                v = None
            if v is not None:
                v = v.decode() if isinstance(v, bytes) else v
                self.l1.set(key, v)
                return {**json.loads(v), "cache": "l2"}
        return None

    async def set(self, key: str, value: dict) -> None:
        v = json.dumps(value)
        self.l1.set(key, v)
        if self.redis is not None:
            try:
                await self.redis.set(key, v, ex=self.ttl_s)
            except Exception as e:
                log.warning("redis set failed: %s", e)
