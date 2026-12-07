"""Admission control: bound concurrent LLM calls and shed load early.

LLM providers enforce tokens-per-minute limits, and a queue that grows without bound
only converts overload into timeouts for everyone. Requests wait at most
`max_wait_s` for a slot; after that they get 503 + Retry-After, which clients and the
load balancer handle well.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager


class Overloaded(Exception):
    pass


class Admission:
    def __init__(self, max_inflight: int, max_wait_s: float):
        self.sem = asyncio.Semaphore(max_inflight)
        self.max_inflight = max_inflight
        self.max_wait_s = max_wait_s
        self.waiting = 0

    @property
    def inflight(self) -> int:
        return self.max_inflight - self.sem._value

    @asynccontextmanager
    async def slot(self):
        self.waiting += 1
        try:
            await asyncio.wait_for(self.sem.acquire(), timeout=self.max_wait_s)
        except TimeoutError:
            raise Overloaded from None
        finally:
            self.waiting -= 1
        try:
            yield
        finally:
            self.sem.release()
