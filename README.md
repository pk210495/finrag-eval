# finrag-eval

[![ci](https://github.com/pk210495/finrag-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/pk210495/finrag-eval/actions/workflows/ci.yml)

Citation-grounded question answering over company financial filings: hybrid retrieval, answers that cite their sources or abstain, an evaluation harness that gates every pull request, and a serving layer designed for 1M+ daily users.

**Results:** on a single 4-vCPU machine the API served **~1,000 requests/second** with cached p50 **5 ms** and 0.06% errors ([load test](loadtest/RESULTS.md)). The design doc covers scaling to 1M daily users, results-day spikes of 3,000 req/s, and the LLM cost at that scale ([DESIGN.md](DESIGN.md)).

## Architecture

```mermaid
flowchart LR
  Q[Question] --> RL[Rate limit<br/>Redis token bucket] --> C1[L1 cache<br/>in-process] --> C2[L2 cache<br/>Redis] --> SF[Coalesce identical<br/>in-flight requests]
  SF --> AD[Admission control<br/>bounded LLM concurrency]
  AD --> R1[BM25] & R2[Dense] --> F[Reciprocal rank fusion] --> RR[Rerank] --> G[Claude: cite or abstain] --> A[Answer + citations]
```

## Evaluation

Retrieval ablation on the bundled sample set (34 questions, 4 unanswerable), using the offline extractive generator so it runs in CI with no API key:

| mode | recall@1 | recall@5 | MRR | answer correct | citation precision | numeric faithfulness | abstention acc. |
|---|---|---|---|---|---|---|---|
| bm25 | 0.933 | 1.0 | 0.956 | 0.867 | 1.0 | 1.0 | 0.912 |
| dense | 0.933 | 1.0 | 0.967 | 0.867 | 1.0 | 1.0 | 0.912 |
| hybrid (RRF) | 0.967 | 1.0 | 0.983 | 0.867 | 1.0 | 1.0 | 0.912 |
| hybrid + rerank | 0.967 | 1.0 | 0.983 | **0.900** | 1.0 | 1.0 | 0.912 |

The sample corpus is three short **fictional** filings, so these numbers show the harness working, not real-world accuracy. For a real benchmark, pull 10-Ks from EDGAR (`scripts/fetch_edgar.py`), write a golden set, and run with `--generator claude --judge`.

| Metric | What it catches |
| --- | --- |
| recall@k, MRR | Retrieval misses (gold = right filing and section) |
| answer correct | Every number in the reference answer appears in the model's answer |
| numeric faithfulness | Numbers in the answer that are not in the cited sources (hallucinated figures) |
| citation precision | Citations pointing at the wrong company's filing |
| abstention accuracy | Answering when it should say "insufficient evidence", and the reverse |
| LLM-as-judge (optional) | Claims not supported by the cited text |

CI fails the pull request if the default mode drops below the thresholds in [`evals/run.py`](src/finrag/evals/run.py).

## Quickstart

```bash
pip install -e ".[dev]"
make test          # 17 tests
make eval          # ablation table + quality gate
make serve         # API on :8000 (offline generator)
curl -s localhost:8000/v1/ask -H 'content-type: application/json' \
  -d '{"question": "What was Kestrel'"'"'s free cash flow in fiscal 2025?"}'
```

For real answers from Claude, sign in with `ant auth login` (or set `ANTHROPIC_API_KEY`) and run with `FINRAG_GENERATOR=claude`. Full stack with a load balancer, 2 API replicas, Redis and Prometheus: `make up`.

## Built for high traffic

| Technique | Where | Why |
| --- | --- | --- |
| Stateless async API, gunicorn + uvicorn workers | [serving/app.py](src/finrag/serving/app.py) | One pod holds hundreds of concurrent LLM calls |
| Two-tier cache with versioned keys | [serving/cache.py](src/finrag/serving/cache.py) | 80% of load test traffic served in single-digit ms |
| Request coalescing | [serving/singleflight.py](src/finrag/serving/singleflight.py) | No thundering herd after a deploy or cache expiry |
| Distributed rate limiting (atomic Lua) | [serving/ratelimit.py](src/finrag/serving/ratelimit.py) | Limits hold across every replica |
| Admission control, 503 + Retry-After | [serving/admission.py](src/finrag/serving/admission.py) | Bounded latency under overload instead of timeouts |
| Immutable, versioned index | [index.py](src/finrag/index.py) | Indexing never touches serving pods; instant rollback |
| KEDA autoscaling on req/s and LLM queue depth | [deploy/k8s](deploy/k8s) | Scales on the real bottleneck, not CPU |
| Zone spread, PDB, preStop drain | [deploy/k8s/deployment.yaml](deploy/k8s/deployment.yaml) | Zero-downtime rollouts |
| Prometheus metrics | `/metrics` | Cache hit rate, coalescing, LLM queue depth, latency |

## Design decisions

- **Tables are never split.** Splitting a table separates numbers from their headers, the most common cause of wrong figures in financial RAG.
- **Hybrid retrieval with RRF.** BM25 wins on exact figures and names; dense wins on paraphrase. RRF fuses by rank, so no score calibration is needed.
- **Cite or abstain.** The prompt requires a citation per claim and an exact abstention token. Metrics check both.
- **Offline fallbacks everywhere.** LSA embeddings, a lexical reranker and an extractive generator let tests, CI and load tests run without model downloads or API spend. Swap in `BAAI/bge-small-en-v1.5`, `BAAI/bge-reranker-base` and Claude via environment variables.

## Layout

```
src/finrag/
  chunking.py        section-aware chunker, tables kept whole
  retrieval/         bm25, dense, hybrid (RRF), rerank
  generate.py        Claude generator (async, refusal fallback) + offline generators
  pipeline.py        retrieve -> generate -> parse citations
  evals/             metrics + ablation runner with quality gate
  serving/           FastAPI app, cache, rate limit, coalescing, admission control
deploy/              Kubernetes manifests, nginx, Prometheus
loadtest/            Locust scenario + results
scripts/             EDGAR 10-K downloader
```

## Limitations

- The bundled corpus is tiny and synthetic. Real 10-Ks need better PDF and table parsing than the HTML-to-markdown script here.
- The extractive generator can't combine facts across sources; it is a baseline for CI, not an answer engine.
- The index is a pickle file. Load only artifacts you built yourself.

MIT License.
