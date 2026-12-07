from __future__ import annotations

import re

_CITE = re.compile(r"\[(\d+)\]")
ABSTAIN = "INSUFFICIENT_EVIDENCE"


def parse_citations(text: str, n_contexts: int) -> list[int]:
    """Return unique, valid 1-based citation indices in order of appearance."""
    seen: list[int] = []
    for m in _CITE.finditer(text):
        i = int(m.group(1))
        if 1 <= i <= n_contexts and i not in seen:
            seen.append(i)
    return seen


def is_abstention(text: str) -> bool:
    return ABSTAIN in text
