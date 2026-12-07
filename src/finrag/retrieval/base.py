from __future__ import annotations

import re
from typing import Protocol

from ..types import Chunk, Hit

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 10) -> list[Hit]: ...


def to_hits(chunks: list[Chunk], scores, k: int) -> list[Hit]:
    order = sorted(range(len(chunks)), key=lambda i: -float(scores[i]))[:k]
    return [Hit(chunks[i], float(scores[i]), r + 1) for r, i in enumerate(order)]
