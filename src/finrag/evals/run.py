"""Run the golden set across retrieval modes, print an ablation table, and enforce a quality gate.

    python -m finrag.evals.run --modes bm25 dense hybrid hybrid_rerank --gate
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from pathlib import Path

from ..chunking import load_corpus
from ..pipeline import MODES, PipelineConfig, RAGPipeline
from . import metrics as M

# CI fails if the default mode drops below these. Raise them as the system improves.
GATE = {"recall@5": 0.90, "answer_correct": 0.70, "numeric_faithfulness": 0.95, "abstention_acc": 0.80}


def load_golden(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


async def evaluate(pipe: RAGPipeline, golden: list[dict], judge: bool = False) -> dict:
    answers = await asyncio.gather(*(pipe.aanswer(g["question"]) for g in golden))
    rows = []
    for g, a in zip(golden, answers, strict=True):
        r = {"id": g["id"], "answerable": g["answerable"], "abstained": a.abstained,
             "latency_ms": a.latency_ms, "answer": a.text}
        if g["answerable"]:
            r |= {"recall@1": M.recall_at_k(a.contexts, g["doc_id"], g["section"], 1),
                  "recall@5": M.recall_at_k(a.contexts, g["doc_id"], g["section"], 5),
                  "mrr": M.reciprocal_rank(a.contexts, g["doc_id"], g["section"]),
                  "answer_correct": 0.0 if a.abstained else M.answer_correct(a.text, g["answer"]),
                  "citation_precision": M.citation_precision(a, g["doc_id"])}
        r["numeric_faithfulness"] = M.numeric_faithfulness(a)
        if judge:
            r["judge_faithfulness"] = await M.llm_judge_faithfulness(a)
        rows.append(r)

    def mean(key, subset=None):
        vals = [r[key] for r in (subset or rows) if key in r]
        return round(statistics.mean(vals), 3) if vals else None

    ans = [r for r in rows if r["answerable"]]
    summary = {k: mean(k, ans) for k in ("recall@1", "recall@5", "mrr", "answer_correct", "citation_precision")}
    summary["numeric_faithfulness"] = mean("numeric_faithfulness")
    if judge:
        summary["judge_faithfulness"] = mean("judge_faithfulness")
    summary["abstention_acc"] = round(statistics.mean(r["abstained"] == (not r["answerable"]) for r in rows), 3)
    lat = sorted(r["latency_ms"] for r in rows)
    summary["p50_ms"] = round(lat[len(lat) // 2], 1)
    summary["p95_ms"] = round(lat[int(len(lat) * 0.95) - 1], 1)
    return {"summary": summary, "rows": rows}


def to_markdown(results: dict[str, dict]) -> str:
    keys = list(next(iter(results.values()))["summary"])
    lines = ["| mode | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 1)]
    for mode, res in results.items():
        lines.append(f"| {mode} | " + " | ".join(str(res["summary"][k]) for k in keys) + " |")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/sample/docs")
    ap.add_argument("--golden", default="data/sample/golden.jsonl")
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--generator", default=None, help="extractive (default) | claude | <model id>")
    ap.add_argument("--judge", action="store_true", help="add LLM-as-judge faithfulness (needs API access)")
    ap.add_argument("--gate", action="store_true", help="exit 1 if the last mode misses the GATE thresholds")
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)

    golden = load_golden(a.golden)
    chunks = load_corpus(a.corpus)
    results = {}
    for mode in a.modes:
        pipe = RAGPipeline(PipelineConfig(corpus=a.corpus, mode=mode, generator=a.generator), chunks=chunks)
        results[mode] = asyncio.run(evaluate(pipe, golden, a.judge))

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    (out / "eval_results.json").write_text(json.dumps(results, indent=2))
    table = to_markdown(results)
    (out / "eval_table.md").write_text(table + "\n")
    print(table)

    if a.gate:
        s = results[a.modes[-1]]["summary"]
        failed = {k: (s[k], v) for k, v in GATE.items() if s.get(k) is not None and s[k] < v}
        if failed:
            print(f"\nQUALITY GATE FAILED for {a.modes[-1]}: " +
                  ", ".join(f"{k}={got} < {need}" for k, (got, need) in failed.items()))
            return 1
        print(f"\nQuality gate passed for {a.modes[-1]}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
