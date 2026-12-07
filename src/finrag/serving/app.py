"""FastAPI service. Request path, cheapest step first:

  rate limit -> L1 cache -> L2 (Redis) cache -> coalesce identical in-flight requests
  -> admission control (bounded LLM concurrency) -> retrieve + generate -> cache fill
"""
from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from .. import index as index_mod
from ..pipeline import PipelineConfig, RAGPipeline
from .admission import Admission, Overloaded
from .cache import AnswerCache, cache_key
from .ratelimit import RateLimiter
from .settings import Settings
from .singleflight import SingleFlight

log = logging.getLogger("finrag")

REQUESTS = Counter("finrag_requests_total", "Requests", ["status"])
CACHE = Counter("finrag_cache_total", "Cache lookups", ["result"])
COALESCED = Counter("finrag_coalesced_total", "Requests served by another in-flight request")
LATENCY = Histogram("finrag_request_seconds", "End-to-end latency",
                    buckets=(.005, .01, .025, .05, .1, .25, .5, 1, 2, 5, 10, 30))
INFLIGHT = Gauge("finrag_llm_inflight", "LLM calls in flight")
QUEUED = Gauge("finrag_llm_waiting", "Requests waiting for an LLM slot")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class Citation(BaseModel):
    n: int
    doc_id: str
    company: str
    section: str


class AskResponse(BaseModel):
    answer: str
    abstained: bool
    citations: list[Citation]
    cache: str
    index_version: str
    latency_ms: float


async def _redis(url: str | None):
    if not url:
        return None
    import redis.asyncio as aioredis

    r = aioredis.from_url(url, socket_timeout=0.25, socket_connect_timeout=0.5)
    try:
        await r.ping()
        return r
    except Exception as e:
        log.warning("Redis unavailable (%s); running with in-process cache and limits only", e)
        return None


def create_app(settings: Settings | None = None, pipeline: RAGPipeline | None = None) -> FastAPI:
    s = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if pipeline is not None:
            app.state.pipe, app.state.version = pipeline, "test"
        elif Path(s.index_path).exists():
            app.state.pipe, app.state.version = index_mod.load(s.index_path)
        else:
            log.warning("No index at %s; building from %s", s.index_path, s.corpus)
            app.state.pipe = RAGPipeline(PipelineConfig(corpus=s.corpus))
            app.state.version = index_mod.corpus_version(app.state.pipe.chunks)
        r = await _redis(s.redis_url)
        app.state.cache = AnswerCache(r, s.cache_ttl_s)
        app.state.limiter = RateLimiter(s.rate_limit_per_min, s.rate_limit_burst, r)
        app.state.flight = SingleFlight()
        app.state.admission = Admission(s.max_inflight_llm, s.max_queue_wait_s)
        app.state.ready = True
        yield
        if r is not None:
            await r.aclose()

    app = FastAPI(title="finrag", version="0.1.0", lifespan=lifespan)

    @app.get("/healthz")
    async def healthz():
        return {"ok": True}

    @app.get("/readyz")
    async def readyz(request: Request):
        if not getattr(request.app.state, "ready", False):
            raise HTTPException(503, "loading")
        return {"ok": True, "index_version": request.app.state.version}

    @app.get("/metrics")
    async def metrics(request: Request):
        adm = request.app.state.admission
        INFLIGHT.set(adm.inflight)
        QUEUED.set(adm.waiting)
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/ask", response_model=AskResponse)
    async def ask(body: AskRequest, request: Request, x_api_key: str | None = Header(default=None)):
        t0 = time.perf_counter()
        st = request.app.state
        client = x_api_key or (request.client.host if request.client else "anon")

        ok, retry = await st.limiter.allow(client)
        if not ok:
            REQUESTS.labels("429").inc()
            return JSONResponse({"detail": "rate limit exceeded"}, status_code=429,
                                headers={"Retry-After": str(max(1, round(retry)))})

        key = cache_key(body.question, st.pipe.cfg.mode, st.version)
        if (hit := await st.cache.get(key)) is not None:
            CACHE.labels(hit["cache"]).inc()
            REQUESTS.labels("200").inc()
            return _respond(hit, hit["cache"], st.version, t0)
        CACHE.labels("miss").inc()

        async def compute() -> dict:
            async with st.admission.slot():
                ans = await asyncio.wait_for(st.pipe.aanswer(body.question), s.request_timeout_s)
            payload = {"answer": ans.text, "abstained": ans.abstained, "citations": [
                {"n": i, "doc_id": ans.contexts[i - 1].chunk.doc_id, "company": ans.contexts[i - 1].chunk.company,
                 "section": ans.contexts[i - 1].chunk.section} for i in ans.citations]}
            await st.cache.set(key, payload)
            return payload

        try:
            payload, shared = await st.flight.do(key, compute)
        except Overloaded:
            REQUESTS.labels("503").inc()
            return JSONResponse({"detail": "overloaded, retry shortly"}, status_code=503,
                                headers={"Retry-After": "2"})
        except TimeoutError:
            REQUESTS.labels("504").inc()
            raise HTTPException(504, "upstream timeout") from None
        if shared:
            COALESCED.inc()
        REQUESTS.labels("200").inc()
        return _respond(payload, "coalesced" if shared else "miss", st.version, t0)

    return app


def _respond(payload: dict, cache: str, version: str, t0: float) -> AskResponse:
    ms = (time.perf_counter() - t0) * 1000
    LATENCY.observe(ms / 1000)
    return AskResponse(answer=payload["answer"], abstained=payload["abstained"],
                       citations=[Citation(**c) for c in payload["citations"]],
                       cache=cache, index_version=version, latency_ms=round(ms, 2))


app = create_app()
