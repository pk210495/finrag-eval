import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finrag.chunking import load_corpus  # noqa: E402
from finrag.pipeline import PipelineConfig, RAGPipeline  # noqa: E402

CORPUS = str(ROOT / "data/sample/docs")
GOLDEN = str(ROOT / "data/sample/golden.jsonl")


@pytest.fixture(scope="session")
def chunks():
    return load_corpus(CORPUS)


@pytest.fixture(scope="session")
def pipe(chunks):
    return RAGPipeline(PipelineConfig(corpus=CORPUS), chunks=chunks)
