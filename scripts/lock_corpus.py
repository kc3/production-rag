#!/usr/bin/env python3
"""Lock the 10-K corpus.

Resolves each ticker's original 10-K filings for the target fiscal years on
SEC EDGAR and writes data/corpus.yaml. Run once, review, and commit the output.
Ingest (Week 2) reads only that manifest.

Usage:
    SEC_CONTACT="Your Name you@example.com" python3 scripts/lock_corpus.py

Standard library only. Follows SEC fair-access rules: a User-Agent with contact
details and well under 10 requests per second.
"""

import json
import os
import sys
import time
import urllib.request
from datetime import date
from pathlib import Path

TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "JPM", "JNJ", "CVX", "WMT"]
FISCAL_YEARS = [2023, 2024, 2025]
OUT = Path(__file__).resolve().parent.parent / "data" / "corpus.yaml"

CONTACT = os.environ.get("SEC_CONTACT")
if not CONTACT or "@" not in CONTACT:
    sys.exit(
        'Set SEC_CONTACT, e.g. SEC_CONTACT="Your Name you@example.com" (SEC requires it).'
    )
USER_AGENT = f"production-rag {CONTACT}"


def get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.load(resp)
    time.sleep(0.2)  # ~5 requests/second, well under the SEC limit of 10
    return data


def ticker_to_cik() -> dict[str, int]:
    rows = get_json("https://www.sec.gov/files/company_tickers.json").values()
    return {r["ticker"]: int(r["cik_str"]) for r in rows}


def columns_to_rows(block: dict) -> list[dict]:
    keys = ["form", "accessionNumber", "reportDate", "filingDate", "primaryDocument"]
    return [dict(zip(keys, vals)) for vals in zip(*(block[k] for k in keys))]


def find_10ks(cik: int) -> tuple[str, dict[int, dict]]:
    """Return company name and {fiscal_year: filing} for original 10-Ks."""
    sub = get_json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
    blocks = [sub["filings"]["recent"]]
    found: dict[int, dict] = {}

    def scan(block: dict) -> None:
        for f in columns_to_rows(block):
            if f["form"] != "10-K" or not f["reportDate"]:
                continue
            # Every company here labels its fiscal year by the calendar year in
            # which the period ends (e.g. NVDA FY2025 ended Jan 2025).
            fy = int(f["reportDate"][:4])
            if fy in FISCAL_YEARS and fy not in found:
                found[fy] = f

    scan(blocks[0])
    # Prolific filers (e.g. JPM) push older 10-Ks out of the "recent" list.
    for extra in sub["filings"].get("files", []):
        if len(found) == len(FISCAL_YEARS):
            break
        scan(get_json(f"https://data.sec.gov/submissions/{extra['name']}"))
    return sub["name"], found


def main() -> None:
    ciks = ticker_to_cik()
    entries, missing = [], []

    for ticker in TICKERS:
        cik = ciks[ticker]
        name, found = find_10ks(cik)
        for fy in FISCAL_YEARS:
            f = found.get(fy)
            if not f:
                missing.append(f"{ticker} FY{fy}")
                continue
            acc = f["accessionNumber"]
            url = (
                f"https://www.sec.gov/Archives/edgar/data/{cik}/"
                f"{acc.replace('-', '')}/{f['primaryDocument']}"
            )
            entries.append(
                {
                    "ticker": ticker,
                    "company": name,
                    "cik": cik,
                    "fiscal_year": fy,
                    "period_end": f["reportDate"],
                    "filed": f["filingDate"],
                    "accession": acc,
                    "url": url,
                    "sha256": None,  # filled on first download (Week 2)
                }
            )
        print(f"{ticker:6} {name}: {sorted(found)}")

    if missing:
        sys.exit(f"Missing filings, manifest not written: {', '.join(missing)}")

    lines = [
        "# 10-K corpus manifest. Ingest reads only this file.",
        f"# Locked {date.today().isoformat()}: {len(TICKERS)} companies x FY{FISCAL_YEARS[0]}-{FISCAL_YEARS[-1]}, original 10-Ks only.",
        "filings:",
    ]
    for e in entries:
        lines.append(f"  - ticker: {e['ticker']}")
        for k in [
            "company",
            "cik",
            "fiscal_year",
            "period_end",
            "filed",
            "accession",
            "url",
        ]:
            v = e[k]
            lines.append(f"    {k}: {json.dumps(v) if isinstance(v, str) else v}")
        lines.append("    sha256: null")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"\nWrote {len(entries)} filings to {OUT}")


if __name__ == "__main__":
    main()
