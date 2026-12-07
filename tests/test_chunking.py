from finrag.chunking import chunk_document, parse_front_matter

DOC = """---
company: Acme Ltd
doc_id: acme
---
# Acme

## Results
Revenue rose.

| Item | FY25 |
| --- | --- |
| Revenue | 100 |
| Profit | 10 |

Margins held.

## Risks
- Supply risk.
"""


def test_front_matter():
    meta, body = parse_front_matter(DOC)
    assert meta["company"] == "Acme Ltd" and body.startswith("# Acme")


def test_tables_kept_whole_and_sections_tagged():
    chunks = chunk_document(DOC)
    tables = [c for c in chunks if c.kind == "table"]
    assert len(tables) == 1
    assert "| Revenue | 100 |" in tables[0].text and "| Profit | 10 |" in tables[0].text
    assert tables[0].section == "Results"
    assert {c.section for c in chunks} >= {"Results", "Risks"}
    assert all(c.text.startswith("Acme Ltd | ") for c in chunks)


def test_chunk_ids_unique(chunks):
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
