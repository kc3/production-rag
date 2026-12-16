"""Write site/filings.json, the demo page's list of filings, from data/corpus.yaml.

    python scripts/build_site_filings.py

Run it after changing the corpus; tests/test_site.py fails when the two differ.
"""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "site" / "filings.json"

# The manifest has the SEC's registered names ("AMAZON COM INC").
NAMES = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "NVDA": "NVIDIA",
    "AMZN": "Amazon",
    "GOOGL": "Alphabet",
    "META": "Meta",
    "JPM": "JPMorganChase",
    "JNJ": "Johnson & Johnson",
    "CVX": "Chevron",
    "WMT": "Walmart",
}


def build() -> str:
    filings = yaml.safe_load((ROOT / "data" / "corpus.yaml").read_text())["filings"]
    companies = [
        {
            "ticker": ticker,
            "name": name,
            "filings": [
                {
                    "year": f["fiscal_year"],
                    "period_end": str(f["period_end"]),
                    "url": f["url"],
                }
                for f in sorted(filings, key=lambda f: f["fiscal_year"])
                if f["ticker"] == ticker
            ],
        }
        for ticker, name in NAMES.items()
    ]
    if sum(len(c["filings"]) for c in companies) != len(filings):
        raise SystemExit("data/corpus.yaml has a ticker that NAMES does not list")
    return json.dumps(companies, indent=2, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    OUT.write_text(build())
    print(f"Wrote {OUT.relative_to(ROOT)}")
