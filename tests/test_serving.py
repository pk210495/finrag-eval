import asyncio

import pytest
from fastapi.testclient import TestClient

from finrag.serving.admission import Admission, Overloaded
from finrag.serving.app import create_app
from finrag.serving.cache import cache_key
from finrag.serving.ratelimit import RateLimiter
from finrag.serving.settings import Settings
from finrag.serving.singleflight import SingleFlight


@pytest.fixture()
def client(pipe):
    s = Settings(redis_url=None, rate_limit_per_min=60, rate_limit_burst=5)
    with TestClient(create_app(s, pipeline=pipe)) as c:
        yield c


def test_ask_then_cache_hit(client):
    q = {"question": "What was Aravalli Foods' profit after tax in FY2025?"}
    r1 = client.post("/v1/ask", json=q, headers={"x-api-key": "a"}).json()
    r2 = client.post("/v1/ask", json=q, headers={"x-api-key": "a"}).json()
    assert "612" in r1["answer"] and r1["cache"] == "miss"
    assert r2["cache"] == "l1" and r2["answer"] == r1["answer"]
    assert r1["citations"][0]["doc_id"] == "aravalli_fy2025"


def test_rate_limit_returns_429(client):
    codes = [client.post("/v1/ask", json={"question": f"question number {i}"},
                         headers={"x-api-key": "b"}).status_code for i in range(8)]
    assert codes[:5] == [200] * 5 and 429 in codes[5:]


def test_cache_key_normalizes_and_versions():
    assert cache_key("What  is X?", "m", "v1") == cache_key("what is x", "m", "v1")
    assert cache_key("what is x", "m", "v1") != cache_key("what is x", "m", "v2")


def test_singleflight_coalesces():
    calls = 0

    async def slow():
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)
        return 42

    async def run():
        sf = SingleFlight()
        return await asyncio.gather(*(sf.do("k", slow) for _ in range(50)))

    results = asyncio.run(run())
    assert calls == 1 and all(r[0] == 42 for r in results)
    assert sum(shared for _, shared in results) == 49


def test_admission_sheds_load():
    async def run():
        adm = Admission(max_inflight=1, max_wait_s=0.01)
        async with adm.slot():
            with pytest.raises(Overloaded):
                async with adm.slot():
                    pass

    asyncio.run(run())


def test_local_rate_limiter_refills():
    async def run():
        rl = RateLimiter(per_minute=6000, burst=1)
        assert (await rl.allow("x"))[0]
        assert not (await rl.allow("x"))[0]
        await asyncio.sleep(0.02)
        assert (await rl.allow("x"))[0]

    asyncio.run(run())


@pytest.mark.skipif(not __import__("os").getenv("REDIS_URL"), reason="needs REDIS_URL")
def test_redis_rate_limiter_is_shared_across_instances():
    import os

    import redis.asyncio as aioredis

    async def run():
        r = aioredis.from_url(os.environ["REDIS_URL"])
        await r.delete("finrag:rl:shared")
        a, b = RateLimiter(60, 2, r), RateLimiter(60, 2, r)  # two "replicas"
        results = [(await a.allow("shared"))[0], (await b.allow("shared"))[0], (await a.allow("shared"))[0]]
        await r.aclose()
        return results

    assert asyncio.run(run()) == [True, True, False]
