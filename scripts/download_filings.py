#!/usr/bin/env python3
"""Download 10-K filings listed in data/corpus.yaml into data/raw/.

Saves each filing as data/raw/{TICKER}/{FISCAL_YEAR}/10-K.htm, sanity-checks it,
and writes its SHA-256 back into the manifest (replacing `sha256: null`).
Re-running skips files whose checksum already matches the manifest.

Usage:
    SEC_CONTACT="Your Name you@example.com" python3 scripts/download_filings.py --ticker MSFT
    SEC_CONTACT="..." python3 scripts/download_filings.py          # all 30 filings

Standard library only.
"""

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "corpus.yaml"
RAW = ROOT / "data" / "raw"


def parse_manifest(text: str) -> list[dict]:
    """Parse the flat YAML that lock_corpus.py writes (no PyYAML needed)."""
    entries, cur = [], None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("- ticker:"):
            cur = {"ticker": s.split(":", 1)[1].strip()}
            entries.append(cur)
        elif cur is not None and ":" in s and not s.startswith("#"):
            key, val = (p.strip() for p in s.split(":", 1))
            cur[key] = None if val == "null" else json.loads(val)
    return entries


def set_checksum(text: str, url: str, sha: str) -> str:
    """Replace the sha256 line that follows the given url line."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == f"url: {json.dumps(url)}":
            for j in range(i + 1, min(i + 4, len(lines))):
                if lines[j].strip().startswith("sha256:"):
                    indent = lines[j][: len(lines[j]) - len(lines[j].lstrip())]
                    lines[j] = f"{indent}sha256: {json.dumps(sha)}"
                    return "\n".join(lines) + "\n"
    raise ValueError(f"url not found in manifest: {url}")


def fetch(url: str, user_agent: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = resp.read()
    time.sleep(0.2)  # stay well under SEC's 10 requests/second
    return body


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ticker", action="append", help="Limit to these tickers (repeatable)"
    )
    args = ap.parse_args()

    contact = os.environ.get("SEC_CONTACT")
    if not contact or "@" not in contact:
        sys.exit(
            'Set SEC_CONTACT, e.g. SEC_CONTACT="Kapil you@example.com" (SEC requires it).'
        )
    user_agent = f"production-rag {contact}"

    text = MANIFEST.read_text()
    wanted = {t.upper() for t in args.ticker} if args.ticker else None
    entries = [e for e in parse_manifest(text) if not wanted or e["ticker"] in wanted]
    if not entries:
        sys.exit(f"No manifest entries match {sorted(wanted or [])}")

    failures = 0
    for e in entries:
        dest = RAW / e["ticker"] / str(e["fiscal_year"]) / "10-K.htm"
        label = f"{e['ticker']} FY{e['fiscal_year']}"

        if (
            dest.exists()
            and e.get("sha256")
            and hashlib.sha256(dest.read_bytes()).hexdigest() == e["sha256"]
        ):
            print(f"{label}: already downloaded, checksum matches")
            continue

        body = fetch(e["url"], user_agent)
        lowered = body[:5_000_000].lower()
        if len(body) < 100_000 or b"item 1a" not in lowered:
            print(
                f"{label}: FAILED sanity check ({len(body):,} bytes, 'Item 1A' found: {b'item 1a' in lowered})"
            )
            failures += 1
            continue

        sha = hashlib.sha256(body).hexdigest()
        if e.get("sha256") and e["sha256"] != sha:
            print(
                f"{label}: WARNING checksum differs from manifest; EDGAR served different bytes"
            )
            failures += 1
            continue

        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(body)
        text = set_checksum(text, e["url"], sha)
        print(f"{label}: saved {dest.relative_to(ROOT)} ({len(body) / 1e6:.1f} MB)")

    MANIFEST.write_text(text)
    if failures:
        sys.exit(f"{failures} filing(s) need attention")


if __name__ == "__main__":
    main()
