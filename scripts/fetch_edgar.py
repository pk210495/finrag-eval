"""Download recent 10-K filings from SEC EDGAR and convert them to markdown for the corpus.

    EDGAR_USER_AGENT="finrag-demo you@example.com" python scripts/fetch_edgar.py --tickers AAPL MSFT NVDA

SEC requires a descriptive User-Agent with contact details and allows at most 10 requests/second.
Each filing's main document is saved to data/edgar/<ticker>_<year>.md with front matter.
"""
from __future__ import annotations

import argparse
import html
import os
import re
import time
from pathlib import Path

import httpx

UA = os.getenv("EDGAR_USER_AGENT")
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"


def html_to_md(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    raw = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</tr>", "\n", raw)
    raw = re.sub(r"(?i)</t[dh]>", " | ", raw)
    text = html.unescape(re.sub(r"<[^>]+>", " ", raw))
    lines = [re.sub(r"[ \t\xa0]+", " ", ln).strip() for ln in text.splitlines()]
    out = []
    for ln in lines:
        if not ln:
            continue
        if re.match(r"(?i)^item\s+\d+[a-z]?\.", ln) and len(ln) < 120:
            out.append(f"\n## {ln}\n")   # 10-K items become sections
        else:
            out.append(ln)
    return "\n\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="+", required=True)
    ap.add_argument("--out", default="data/edgar")
    a = ap.parse_args()
    if not UA:
        raise SystemExit("Set EDGAR_USER_AGENT (SEC requires contact details).")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with httpx.Client(headers={"User-Agent": UA}, timeout=30, follow_redirects=True) as c:
        cik_by_ticker = {v["ticker"]: v["cik_str"] for v in c.get(TICKERS_URL).json().values()}
        for t in a.tickers:
            cik = cik_by_ticker[t.upper()]
            recent = c.get(SUBMISSIONS.format(cik=cik)).json()["filings"]["recent"]
            i = recent["form"].index("10-K")
            acc, doc, date = recent["accessionNumber"][i].replace("-", ""), recent["primaryDocument"][i], recent["filingDate"][i]
            time.sleep(0.2)
            body = html_to_md(c.get(ARCHIVE.format(cik=cik, acc=acc, doc=doc)).text)
            name = f"{t.lower()}_{date[:4]}"
            (out / f"{name}.md").write_text(
                f"---\ncompany: {t.upper()}\ndoc_id: {name}\nfiling_date: {date}\nsource: SEC EDGAR 10-K\n---\n{body}")
            print(f"saved {name}.md ({len(body):,} chars)")
            time.sleep(0.2)


if __name__ == "__main__":
    main()
