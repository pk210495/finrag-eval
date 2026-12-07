"""Request coalescing: concurrent identical requests share one in-flight computation.

When a popular question misses the cache (a cold start, or right after a new index
is published), hundreds of users can ask it in the same second. Without coalescing,
each becomes a separate LLM call: a thundering herd.
"""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")


class SingleFlight:
    def __init__(self) -> None:
        self._inflight: dict[str, asyncio.Future] = {}

    async def do(self, key: str, fn: Callable[[], Awaitable[T]]) -> tuple[T, bool]:
        """Run fn once per key at a time. Returns (result, shared) where shared means coalesced."""
        if key in self._inflight:
            return await asyncio.shield(self._inflight[key]), True
        fut = asyncio.get_running_loop().create_future()
        self._inflight[key] = fut
        try:
            result = await fn()
            fut.set_result(result)
            return result, False
        except BaseException as e:
            fut.set_exception(e)
            fut.exception()  # mark retrieved so lone failures don't log warnings
            raise
        finally:
            self._inflight.pop(key, None)
