# Load test results

**Run 1 (2026-12-07): about 1,000 requests/second from a single 4-vCPU machine, with 0.06% errors.**

## Setup

| Item | Value |
| --- | --- |
| Hardware | 1 Linux VM, 4 vCPU, 15 GB RAM. Locust, Redis and the API all shared it |
| API | gunicorn + 3 uvicorn workers, `FINRAG_MAX_INFLIGHT_LLM=256` per worker |
| Cache | Redis 7 (L2) + in-process LRU (L1), cold at start |
| Generator | `simulated`: real retrieval + extractive answer + 800 ms sleep standing in for LLM latency |
| Traffic | 1,500 concurrent users, 0.5-2 s think time, 75 s; 80% popular questions (Zipf), 20% unique long tail |

## Results

| Traffic | Requests | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Errors |
| --- | --- | --- | --- | --- | --- | --- |
| Popular (cacheable) | 59,958 | 798 | 5 | 32 | 130 | 0.05% |
| Long tail (cache miss, LLM path) | 14,829 | 197 | 820 | 870 | 960 | 0.07% |
| All | 74,787 | 996 | 7 | 830 | 880 | 0.06% |

Raw Locust stats: [results/run1_stats.csv](results/run1_stats.csv).

## How to read this

- Cache misses cost the simulated LLM's 800 ms plus about 20 ms of retrieval and overhead. The service adds little on top of the model.
- Cached answers return in single-digit milliseconds, so the cache hit rate drives both latency and LLM spend.
- The 42 errors were closed connections; the run produced no 429s or 503s. The load generator ran on the same 4 vCPUs, so the API alone can take more than this.
- This is one box. The horizontal-scaling numbers in [DESIGN.md](../DESIGN.md) come from these per-pod figures, with headroom added.

## Reproduce

```bash
redis-server --daemonize yes
FINRAG_GENERATOR=simulated REDIS_URL=redis://localhost:6379/0 make serve
make loadtest
```
