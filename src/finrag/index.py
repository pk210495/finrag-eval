"""Build an immutable, versioned index artifact offline; API pods load it read-only.

Why: indexing is slow and bursty, serving is latency-sensitive. Separating them lets
API pods scale horizontally with no shared mutable state. A new corpus produces a
new version; roll it out like any other deploy (blue/green), and cache keys change
with it.

    python -m finrag.index --corpus data/sample/docs --out artifacts/index.pkl
"""
from __future__ import annotations

import argparse
import hashlib
import pickle
from pathlib import Path

from .chunking import load_corpus
from .generate import build_generator
from .pipeline import PipelineConfig, RAGPipeline


def corpus_version(chunks) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c.chunk_id.encode())
        h.update(c.text.encode())
    return h.hexdigest()[:12]


def build(corpus: str, out: str, mode: str = "hybrid_rerank") -> str:
    chunks = load_corpus(corpus)
    pipe = RAGPipeline(PipelineConfig(corpus=corpus, mode=mode), chunks=chunks)
    pipe.generator = None  # generators hold network clients; recreated at load time
    version = corpus_version(chunks)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump({"version": version, "pipeline": pipe}, f)
    return version


def load(path: str, generator: str | None = None) -> tuple[RAGPipeline, str]:
    # Only load index files you built yourself: pickle executes code from the file.
    with open(path, "rb") as f:
        obj = pickle.load(f)
    pipe: RAGPipeline = obj["pipeline"]
    pipe.generator = build_generator(generator)
    return pipe, obj["version"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/sample/docs")
    ap.add_argument("--out", default="artifacts/index.pkl")
    ap.add_argument("--mode", default="hybrid_rerank")
    a = ap.parse_args()
    print(f"index version {build(a.corpus, a.out, a.mode)} -> {a.out}")


if __name__ == "__main__":
    main()
