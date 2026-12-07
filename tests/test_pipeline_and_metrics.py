import asyncio

from conftest import CORPUS, GOLDEN

from finrag.citations import parse_citations
from finrag.evals import metrics as M
from finrag.evals.run import GATE, evaluate, load_golden
from finrag.pipeline import PipelineConfig, RAGPipeline


def test_parse_citations_dedupes_and_bounds():
    assert parse_citations("a [2] b [2] c [9] d [1]", n_contexts=3) == [2, 1]


def test_answer_cites_and_abstains(pipe):
    a = pipe.answer("What was Kestrel's free cash flow in fiscal 2025?")
    assert "214" in a.text and a.citations and not a.abstained
    assert M.numeric_faithfulness(a) == 1.0
    assert pipe.answer("Who is the CEO of Kestrel Payments?").abstained


def test_answer_correct_numbers():
    assert M.answer_correct("Free cash flow was USD 214 million [1]", "USD 214 million") == 1.0
    assert M.answer_correct("USD 241 million", "USD 214 million") == 0.0


def test_quality_gate_on_sample(chunks):
    pipe = RAGPipeline(PipelineConfig(corpus=CORPUS), chunks=chunks)
    s = asyncio.run(evaluate(pipe, load_golden(GOLDEN)))["summary"]
    for k, v in GATE.items():
        assert s[k] >= v, (k, s[k], v)
