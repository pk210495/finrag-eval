"""Answer generation. Every answer must cite its evidence or abstain."""
from __future__ import annotations

import os
import re
from typing import Protocol

from .citations import ABSTAIN
from .retrieval.base import tokenize
from .types import Hit

SYSTEM_PROMPT = f"""You answer questions about company financial filings using only the numbered sources provided.

Rules:
- Cite every factual claim with the source number in square brackets, for example [2].
- Quote figures exactly as written in the source, including units and currency.
- If the sources do not contain the answer, reply with exactly {ABSTAIN} and nothing else.
- Answer in one to three sentences."""


def format_sources(hits: list[Hit]) -> str:
    return "\n\n".join(
        f"[{i}] ({h.chunk.company} | {h.chunk.section})\n{h.chunk.text}" for i, h in enumerate(hits, 1)
    )


def _table_rows(table: str) -> list[str]:
    """Render each data row as 'header: value' pairs so numbers keep their column meaning."""
    rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in table.splitlines()]
    rows = [r for r in rows if not all(set(c) <= set("-: ") for c in r)]
    if len(rows) < 2:
        return [table]
    header = rows[0]
    return ["; ".join(f"{h}: {v}" for h, v in zip(header, r, strict=False)) for r in rows[1:]]


class Generator(Protocol):
    name: str

    async def agenerate(self, question: str, hits: list[Hit]) -> tuple[str, dict]: ...


class ClaudeGenerator:
    """Claude via the Anthropic Python SDK (async client, so one worker serves many requests).

    Server-side refusal fallback is enabled, so a declined request is retried on the
    fallback model inside the same call.
    """

    def __init__(self, model: str | None = None, max_tokens: int = 1024):
        from anthropic import AsyncAnthropic

        self.client = AsyncAnthropic()
        self.model = model or os.getenv("FINRAG_LLM_MODEL", "claude-opus-5-5")
        self.max_tokens = max_tokens
        self.name = self.model

    async def agenerate(self, question: str, hits: list[Hit]) -> tuple[str, dict]:
        resp = await self.client.beta.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": os.getenv("FINRAG_LLM_EFFORT", "low")},
            system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            messages=[{
                "role": "user",
                "content": f"Sources:\n\n{format_sources(hits)}\n\nQuestion: {question}",
            }],
        )
        usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens,
                 "model": resp.model, "stop_reason": resp.stop_reason}
        if resp.stop_reason == "refusal":
            return ABSTAIN, usage
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        return text, usage


class ExtractiveGenerator:
    """Deterministic, offline generator: returns the best-supported source sentence with its citation.

    It exists so tests, CI and load tests run without an API key or spend. It is a baseline,
    not a substitute for an LLM: it cannot combine facts across sources.
    """

    name = "extractive"

    def __init__(self, min_overlap: float = 0.5):
        self.min_overlap = min_overlap

    async def agenerate(self, question: str, hits: list[Hit]) -> tuple[str, dict]:
        stop = {"what", "was", "the", "in", "of", "did", "how", "is", "a", "an", "and", "to", "for",
                "its", "why", "which", "much", "many", "does", "from", "as", "at", "on", "by", "s",
                "fiscal", "report", "reported", "come", "comes", "came"}
        names = {t for h in hits for t in tokenize(h.chunk.company)} | {"ltd", "inc"}
        # Score on content words only: matching the company name alone is not evidence.
        q = {t for t in tokenize(question) if t not in stop and t not in names}
        best, best_score, best_i = "", 0.0, 0
        for i, h in enumerate(hits[:5], 1):
            body = h.chunk.text.split("\n", 1)[-1]
            units = _table_rows(body) if h.chunk.kind == "table" else re.split(r"(?<=[.!?])\s+", body)
            for s in units:
                score = len(q & set(tokenize(s))) / (len(q) or 1)
                if score > best_score:
                    best, best_score, best_i = s.strip(" |"), score, i
        if best_score < self.min_overlap:
            return ABSTAIN, {}
        return f"{best} [{best_i}]", {}


class SimulatedLLMGenerator(ExtractiveGenerator):
    """Extractive answer plus an artificial delay that stands in for LLM latency.

    Used by load tests to exercise caching, coalescing and admission control under
    realistic timing without paying for millions of tokens.
    """

    name = "simulated"

    def __init__(self, latency_ms: float | None = None):
        super().__init__()
        self.latency_s = (latency_ms or float(os.getenv("FINRAG_SIM_LATENCY_MS", "800"))) / 1000

    async def agenerate(self, question, hits):
        import asyncio

        await asyncio.sleep(self.latency_s)
        return await super().agenerate(question, hits)


def build_generator(name: str | None = None) -> Generator:
    name = name or os.getenv("FINRAG_GENERATOR", "extractive")
    if name == "extractive":
        return ExtractiveGenerator()
    if name == "simulated":
        return SimulatedLLMGenerator()
    return ClaudeGenerator(model=name if name != "claude" else None)
