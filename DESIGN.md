# finrag: system design for 1M+ users

**Summary.** A stateless async API, a versioned read-only index, and a two-tier cache can serve 1M daily users from 3 API pods at normal peak and 12 on a results-day spike. The real limits are LLM throughput and cost, not compute. Cache hit rate, model routing and admission control are the controls that matter.

## 1. Requirements

| Requirement | Target |
| --- | --- |
| Users | 1M daily active, 5 questions/user/day = 5M requests/day |
| Peak load | 10x average in the busiest hour (~600 req/s); 5x more on results days (~3,000 req/s) |
| Latency | Cached p95 < 100 ms; uncached p95 < 3 s (dominated by the LLM) |
| Availability | 99.9% monthly (43 min of downtime) |
| Correctness | Every answer cites a source or abstains; faithfulness gated in CI |

## 2. Architecture

```mermaid
flowchart LR
  U[Clients] --> CDN[CDN / WAF] --> LB[Load balancer]
  LB --> API1[API pod]
  LB --> API2[API pod]
  LB --> APIn[API pod ... autoscaled]
  API1 & API2 & APIn <--> R[(Redis: L2 cache + rate limits)]
  API1 & API2 & APIn --> LLM[LLM gateway: Claude API / Bedrock<br/>with fallback model]
  API1 & API2 & APIn -. scrape .-> P[Prometheus + Grafana]
  subgraph Offline
    S[Filings: EDGAR, annual reports] --> Q[[Ingestion queue]] --> W[Index builder workers] --> OBJ[(Object store: versioned index)]
  end
  OBJ -- load at pod start --> API1 & API2 & APIn
```

Each API pod holds the retrieval index in memory, read-only. Pods share no mutable state except Redis, so they scale horizontally with no coordination.

## 3. Request path

Each step is cheaper than the next, and each one stops some of the traffic before the expensive part.

1. **Rate limit** (Redis token bucket, one atomic Lua script, ~0.3 ms). Protects the LLM budget from one noisy client. Returns 429 with `Retry-After`.
2. **L1 cache** (in-process LRU). No network hop. Absorbs the hottest questions on every pod.
3. **L2 cache** (Redis). Shared across pods. Keys include the index version, so a new index invalidates old answers without a flush.
4. **Request coalescing** (single-flight). Concurrent identical misses share one LLM call. This prevents a thundering herd when a popular question misses the cache after a deploy.
5. **Admission control** (bounded semaphore per pod). Caps concurrent LLM calls. A request that can't get a slot within 2 s gets a 503 instead of joining a queue that only turns overload into timeouts.
6. **Retrieve + generate.** Retrieval runs in a thread so it doesn't block the event loop; generation uses the async Anthropic client.

## 4. Capacity plan

| Quantity | Normal peak | Results-day spike | How derived |
| --- | --- | --- | --- |
| Requests/s | 600 | 3,000 | 5M/day / 86,400 x 10, then x 5 |
| Cache hit rate | 80% | 85% | Measured 80% in the load test with a Zipf mix; spikes are more skewed |
| LLM calls/s | 120 | 450 | Requests x miss rate |
| Concurrent LLM calls | ~180 | ~680 | Little's law: calls/s x 1.5 s average LLM latency |
| API pods (2 vCPU each) | 3 | 12 | Measured ~1,000 req/s per 4 vCPU = ~500 per pod; plan 250 per pod (50% headroom); minimum 3 for zone redundancy |
| Redis | 1 primary + replica | Same, ~40k ops/s | 3 ops per request; one Redis node handles over 100k ops/s |
| Input tokens/min | ~11M | ~40M | 1,500 input tokens per call (5 chunks + prompt) |

**The bottleneck is the LLM.** 40M input tokens per minute is above default API rate limits. The plan:

- **Raise the hit rate first.** Add a semantic cache (embed the question; reuse the answer when cosine similarity > 0.95 and the same company and period are named). Each +5 points of hit rate removes about 25% of spike LLM traffic.
- **Route by difficulty.** Single-fact lookups go to a small, fast model; multi-hop or comparison questions go to a larger one. Most financial Q&A traffic is single-fact.
- **Prompt caching** on the fixed system prompt cuts repeated input cost.
- **Spread across providers and regions** (Claude API plus Bedrock in two regions) behind one gateway, with provisioned throughput for the baseline.
- **Degrade gracefully.** When admission control sheds load, return the best retrieved passages with citations and no generated answer, so users still get an answer.

## 5. Cost

LLM cost at normal load is about 1M uncached calls/day x (1,500 input + 150 output tokens).

| Model routing | Cost per call | Daily LLM cost | Notes |
| --- | --- | --- | --- |
| All on the largest model | ~$0.009 | ~$9,000 | Opus-class pricing |
| 80% small model, 20% large | ~$0.002 | ~$2,000 | Router plus eval to confirm no accuracy loss |
| Same, plus semantic cache at 90% hit rate | ~$0.002 | ~$1,000 | Half the LLM calls of the row above |

Compute is small next to this: 3-12 pods of 2 vCPU plus a Redis pair costs a few hundred dollars a day at most. The prices are list prices as of December 2026; check them before quoting.

## 6. Scaling each tier

| Tier | Scales by | Signal | Notes |
| --- | --- | --- | --- |
| API pods | Horizontal, KEDA | Req/s per pod and LLM queue depth | CPU is a poor signal for an I/O-bound service ([autoscaling.yaml](deploy/k8s/autoscaling.yaml)) |
| Retrieval index | Replicated in every pod | Corpus size | In memory up to ~1M chunks (~1.5 GB at 384-dim float32). Beyond that, move to OpenSearch k-NN with sharding |
| Redis | Vertical, then cluster mode | Memory, ops/s | `allkeys-lru` eviction; the cache is an optimization, so the API fails open if Redis is down |
| Ingestion | Queue + workers | Queue depth | Indexing never touches serving pods; a new index is a new version, rolled out blue/green |
| LLM | Provider quotas, multi-region | Tokens/min, 429 rate | Admission control keeps load within quota |

## 7. Failure modes

| Failure | Effect | Mitigation |
| --- | --- | --- |
| Redis down | Lose L2 cache and shared rate limits | Fail open to the L1 cache and per-pod limits; alert |
| LLM provider 429s or outage | Uncached requests fail | Server-side fallback model, second provider, then the passages-only response |
| Traffic spike faster than autoscaling | Queueing, latency | Admission control sheds with 503 + Retry-After; HPA doubles pods every 30 s |
| Bad index or prompt release | Wrong answers at scale | CI eval gate blocks the merge; versioned index allows instant rollback |
| Pod killed mid-request | Dropped requests | preStop drain, PDB `minAvailable: 66%`, zone spread |
| Prompt injection in filings | Model follows text in a document | Sources are passed as data in the user turn; output must cite; abstain on low evidence |

## 8. Observability

- **Golden signals** on `/metrics`: request rate by status, latency histogram, cache hits by tier, coalesced requests, LLM calls in flight and waiting.
- **Quality in production:** sample 1% of answers for LLM-as-judge faithfulness offline and alert on drift. Track abstention rate; a jump usually means a retrieval regression.
- **SLO alerts** on burn rate (99.9% availability, cached p95 < 100 ms).

## 9. Trade-offs

| Decision | Chosen | Alternative | Why |
| --- | --- | --- | --- |
| Index location | In-memory, per pod | Central vector DB | Fewer network hops and no shared failure point at this corpus size. Switch at about 1M chunks |
| Fusion | Reciprocal rank fusion | Weighted score sum | No score calibration needed between BM25 and cosine |
| Cache | Exact match, versioned keys | Semantic only | Exact match is safe and free. Semantic cache is next, behind an eval |
| Overload | Shed with 503 | Unbounded queue | Bounded latency for admitted requests; clients retry |
| Index format | Pickle artifact | Custom serialization | Simple for a demo. Only load artifacts you built; production would use a signed artifact or a vector store |
