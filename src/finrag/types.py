from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Chunk:
    """A retrievable unit of a filing. Tables are never split across chunks."""

    chunk_id: str
    doc_id: str
    company: str
    section: str
    text: str
    kind: str = "text"  # "text" | "table"


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int


@dataclass
class Answer:
    question: str
    text: str
    citations: list[int]          # 1-based indices into `contexts`
    contexts: list[Hit]
    abstained: bool
    latency_ms: float
    usage: dict = field(default_factory=dict)
