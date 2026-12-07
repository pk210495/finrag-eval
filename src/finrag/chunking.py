"""Section-aware chunking for markdown-like filings.

Design choices (each is a common interview question):
- Split on headings first, so every chunk knows its section. Section names are a strong
  retrieval signal ("Risk Factors", "Liquidity") and make citations readable.
- Keep markdown tables whole and prefix them with the section title. Splitting a table
  separates numbers from their column headers and is the most common cause of wrong
  numeric answers in financial RAG.
- Pack paragraphs up to `max_chars` with a one-paragraph overlap, instead of fixed-size
  windows that cut sentences.
"""
from __future__ import annotations

import re
from pathlib import Path

from .types import Chunk

_FRONT = re.compile(r"^---\n(.*?)\n---\n", re.S)


def parse_front_matter(raw: str) -> tuple[dict, str]:
    m = _FRONT.match(raw)
    if not m:
        return {}, raw
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, raw[m.end():]


def _blocks(body: str) -> list[tuple[str, str]]:
    """Return (kind, text) blocks: tables kept whole, other text split on blank lines."""
    out: list[tuple[str, str]] = []
    buf: list[str] = []
    table: list[str] = []
    for line in body.splitlines():
        if line.strip().startswith("|"):
            if buf:
                out.append(("text", "\n".join(buf).strip()))
                buf = []
            table.append(line)
            continue
        if table:
            out.append(("table", "\n".join(table)))
            table = []
        if not line.strip():
            if buf:
                out.append(("text", "\n".join(buf).strip()))
                buf = []
        else:
            buf.append(line)
    if table:
        out.append(("table", "\n".join(table)))
    if buf:
        out.append(("text", "\n".join(buf).strip()))
    return [b for b in out if b[1]]


def chunk_document(raw: str, doc_id: str | None = None, max_chars: int = 900) -> list[Chunk]:
    meta, body = parse_front_matter(raw)
    doc_id = doc_id or meta.get("doc_id", "doc")
    company = meta.get("company", "")
    sections = re.split(r"^(#{1,3} .+)$", body, flags=re.M)
    chunks: list[Chunk] = []
    section = "Preamble"
    n = 0

    def emit(text: str, kind: str) -> None:
        nonlocal n
        header = f"{company} | {section}\n" if company else f"{section}\n"
        chunks.append(Chunk(f"{doc_id}::{n:03d}", doc_id, company, section, header + text, kind))
        n += 1

    for part in sections:
        if re.match(r"^#{1,3} ", part):
            section = part.lstrip("#").strip()
            continue
        pending: list[str] = []
        for kind, text in _blocks(part):
            if kind == "table":
                if pending:
                    emit("\n\n".join(pending), "text")
                    pending = []
                emit(text, "table")
                continue
            if pending and sum(len(p) for p in pending) + len(text) > max_chars:
                emit("\n\n".join(pending), "text")
                pending = pending[-1:]  # one-paragraph overlap
            pending.append(text)
        if pending:
            emit("\n\n".join(pending), "text")
    return [c for c in chunks if c.section != "Preamble" or c.text.strip()]


def load_corpus(path: str | Path, max_chars: int = 900) -> list[Chunk]:
    """Load every .md/.txt file under `path` (PDFs: convert first with scripts/pdf_to_md.py)."""
    root = Path(path)
    chunks: list[Chunk] = []
    for f in sorted(root.rglob("*")):
        if f.suffix.lower() in {".md", ".txt"}:
            chunks.extend(chunk_document(f.read_text(encoding="utf-8"), max_chars=max_chars))
    if not chunks:
        raise FileNotFoundError(f"No .md or .txt documents under {root}")
    return chunks
