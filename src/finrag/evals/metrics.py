"""Evaluation metrics. Each is cheap, deterministic and explainable; the LLM judge is optional."""
from __future__ import annotations

import re

from ..retrieval.base import tokenize
from ..types import Answer, Hit

_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _NUM.findall(text or "")}


def is_gold(hit: Hit, doc_id: str, section: str) -> bool:
    return hit.chunk.doc_id == doc_id and hit.chunk.section == section


def recall_at_k(hits: list[Hit], doc_id: str, section: str, k: int) -> float:
    return float(any(is_gold(h, doc_id, section) for h in hits[:k]))


def reciprocal_rank(hits: list[Hit], doc_id: str, section: str) -> float:
    for h in hits:
        if is_gold(h, doc_id, section):
            return 1.0 / h.rank
    return 0.0


def answer_correct(answer: str, reference: str) -> float:
    """Key-fact match: every number in the reference appears in the answer.

    For references with no numbers, fall back to token recall >= 0.6.
    """
    ref_nums = numbers(reference)
    if ref_nums:
        return float(ref_nums <= numbers(answer))
    ref = set(tokenize(reference))
    return float(len(ref & set(tokenize(answer))) / (len(ref) or 1) >= 0.6)


def numeric_faithfulness(ans: Answer) -> float:
    """Share of numbers in the answer that appear in the sources it cites.

    Hallucinated figures are the costliest failure in financial QA, and this catches them
    without an LLM call. Citation markers themselves are excluded.
    """
    if ans.abstained:
        return 1.0
    body = re.sub(r"\[\d+\]", "", ans.text)
    nums = numbers(body)
    if not nums:
        return 1.0
    cited = " ".join(ans.contexts[i - 1].chunk.text for i in ans.citations)
    return len(nums & numbers(cited)) / len(nums)


def citation_precision(ans: Answer, doc_id: str | None) -> float:
    """Share of citations that point at the right filing."""
    if ans.abstained or not ans.citations:
        return 0.0 if not ans.abstained else 1.0
    good = sum(ans.contexts[i - 1].chunk.doc_id == doc_id for i in ans.citations)
    return good / len(ans.citations)


JUDGE_PROMPT = """You grade whether an answer is fully supported by the sources it cites.
Reply with one word: SUPPORTED, PARTIAL or UNSUPPORTED.

Sources:
{sources}

Answer:
{answer}"""


async def llm_judge_faithfulness(ans: Answer, model: str = "claude-haiku-5-5") -> float:
    """Optional LLM-as-judge faithfulness score (1, 0.5 or 0). Needs Anthropic credentials."""
    from anthropic import AsyncAnthropic

    if ans.abstained:
        return 1.0
    cited = "\n\n".join(f"[{i}] {ans.contexts[i - 1].chunk.text}" for i in ans.citations) or "(none)"
    resp = await AsyncAnthropic().messages.create(
        model=model, max_tokens=256,
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(sources=cited, answer=ans.text)}],
    )
    verdict = "".join(b.text for b in resp.content if b.type == "text").upper()
    return 1.0 if "UNSUPPORTED" not in verdict and "SUPPORTED" in verdict and "PARTIAL" not in verdict \
        else 0.5 if "PARTIAL" in verdict else 0.0
