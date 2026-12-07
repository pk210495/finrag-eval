"""Token-bucket rate limiting, per API key.

With Redis, the bucket update is one atomic Lua script, so limits hold across every
replica. Without Redis it falls back to a per-process bucket (fine for local runs).
"""
from __future__ import annotations

import time

LUA_TOKEN_BUCKET = """
local key = KEYS[1]
local rate = tonumber(ARGV[1])      -- tokens per second
local burst = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local b = redis.call('HMGET', key, 'tokens', 'ts')
local tokens = tonumber(b[1]) or burst
local ts = tonumber(b[2]) or now
tokens = math.min(burst, tokens + (now - ts) * rate)
local allowed = 0
if tokens >= 1 then tokens = tokens - 1; allowed = 1 end
redis.call('HSET', key, 'tokens', tokens, 'ts', now)
redis.call('EXPIRE', key, math.ceil(burst / rate) + 1)
return {allowed, tostring(tokens)}
"""


class RateLimiter:
    def __init__(self, per_minute: int, burst: int, redis=None):
        self.rate = per_minute / 60.0
        self.burst = burst
        self.redis = redis
        self._script = redis.register_script(LUA_TOKEN_BUCKET) if redis is not None else None
        self._local: dict[str, tuple[float, float]] = {}

    async def allow(self, client_id: str) -> tuple[bool, float]:
        """Return (allowed, seconds until a token is available)."""
        now = time.time()
        if self._script is not None:
            try:
                allowed, tokens = await self._script(keys=[f"finrag:rl:{client_id}"],
                                                     args=[self.rate, self.burst, now])
                tokens = float(tokens)
                return bool(int(allowed)), 0.0 if allowed else (1 - tokens) / self.rate
            except Exception:
                pass  # fail open to the local bucket if Redis is unavailable
        tokens, ts = self._local.get(client_id, (self.burst, now))
        tokens = min(self.burst, tokens + (now - ts) * self.rate)
        if tokens >= 1:
            self._local[client_id] = (tokens - 1, now)
            return True, 0.0
        self._local[client_id] = (tokens, now)
        return False, (1 - tokens) / self.rate
