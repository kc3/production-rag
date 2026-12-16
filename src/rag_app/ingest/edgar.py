"""Ingest step 1: fetch the 10-Ks listed in data/corpus.yaml, store the raw HTML,
and register each filing in the `documents` table.

    python -m rag_app.ingest.edgar --ticker MSFT   # one company
    python -m rag_app.ingest.edgar                 # all 30 filings
    python -m rag_app.ingest.edgar --no-db         # download only, no Postgres

Environment:
    SEC_CONTACT     required by the SEC, e.g. "Your Name you@example.com"
    RAG_RAW_STORE   where raw HTML goes: data/raw (default) or s3://bucket/prefix
    DATABASE_URL    Postgres to register filings in (unless --no-db)

Idempotent: a filing whose stored bytes already match the manifest checksum is
not downloaded again. The manifest's sha256 is filled in on first download, and
a later mismatch is an error, never a silent overwrite. Checksums cover the filing
without the script tag that SEC.gov's web server adds to every page (see
`strip_injected_script`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Protocol

import yaml

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "data" / "corpus.yaml"
DEFAULT_STORE = str(ROOT / "data" / "raw")

MIN_BYTES = 100_000
SEC_MIN_INTERVAL = 0.15  # ~6.7 requests/second, under the SEC limit of 10
RETRY_STATUSES = {429, 500, 502, 503, 504}


# --- Manifest --------------------------------------------------------------


@dataclass(frozen=True)
class Filing:
    ticker: str
    company: str
    cik: int
    fiscal_year: int
    period_end: date
    filed: date
    accession: str
    url: str
    sha256: str | None

    @property
    def key(self) -> str:
        """Storage key, relative to the store root."""
        return f"{self.ticker}/{self.fiscal_year}/10-K.htm"

    @property
    def label(self) -> str:
        return f"{self.ticker} FY{self.fiscal_year}"


def load_manifest(path: Path = MANIFEST) -> list[Filing]:
    data = yaml.safe_load(path.read_text())
    return [
        Filing(
            ticker=f["ticker"],
            company=f["company"],
            cik=int(f["cik"]),
            fiscal_year=int(f["fiscal_year"]),
            period_end=date.fromisoformat(str(f["period_end"])),
            filed=date.fromisoformat(str(f["filed"])),
            accession=f["accession"],
            url=f["url"],
            sha256=f.get("sha256"),
        )
        for f in data["filings"]
    ]


def set_checksum(text: str, url: str, sha: str) -> str:
    """Fill in the sha256 line after a given url line, leaving the rest of the file untouched."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == f"url: {json.dumps(url)}":
            for j in range(i + 1, min(i + 4, len(lines))):
                if lines[j].strip().startswith("sha256:"):
                    indent = lines[j][: len(lines[j]) - len(lines[j].lstrip())]
                    lines[j] = f"{indent}sha256: {json.dumps(sha)}"
                    return "\n".join(lines) + "\n"
    raise ValueError(f"url not found in manifest: {url}")


# --- Storage ---------------------------------------------------------------


class Store(Protocol):
    def read(self, key: str) -> bytes | None: ...
    def write(self, key: str, data: bytes) -> None: ...
    def uri(self, key: str) -> str: ...


class LocalStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def read(self, key: str) -> bytes | None:
        path = self.root / key
        return path.read_bytes() if path.exists() else None

    def write(self, key: str, data: bytes) -> None:
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(path)  # atomic: never leaves a half-written filing behind

    def uri(self, key: str) -> str:
        path = self.root / key
        try:
            return str(path.relative_to(ROOT))
        except ValueError:
            return str(path)


class S3Store:
    def __init__(self, bucket: str, prefix: str = "", client: Any = None) -> None:
        if client is None:
            import boto3

            client = boto3.client("s3")
        self.bucket, self.prefix, self.client = bucket, prefix.strip("/"), client

    def _key(self, key: str) -> str:
        return f"{self.prefix}/{key}" if self.prefix else key

    def read(self, key: str) -> bytes | None:
        try:
            resp = self.client.get_object(Bucket=self.bucket, Key=self._key(key))
        except self.client.exceptions.NoSuchKey:
            return None
        return resp["Body"].read()

    def write(self, key: str, data: bytes) -> None:
        self.client.put_object(
            Bucket=self.bucket, Key=self._key(key), Body=data, ContentType="text/html"
        )

    def uri(self, key: str) -> str:
        return f"s3://{self.bucket}/{self._key(key)}"


def store_from_uri(uri: str) -> Store:
    if uri.startswith("s3://"):
        bucket, _, prefix = uri.removeprefix("s3://").partition("/")
        return S3Store(bucket, prefix)
    return LocalStore(uri)


# --- SEC client ------------------------------------------------------------


class SecClient:
    """Rate-limited HTTP GET with retries, following SEC fair-access rules."""

    def __init__(
        self, contact: str, sleep: Callable[[float], None] = time.sleep
    ) -> None:
        if "@" not in contact:
            raise ValueError("SEC_CONTACT must include an email address")
        self.user_agent = f"production-rag {contact}"
        self.sleep = sleep
        self._last = 0.0

    def get(self, url: str, attempts: int = 5) -> bytes:
        for attempt in range(attempts):
            wait = SEC_MIN_INTERVAL - (time.monotonic() - self._last)
            if wait > 0:
                self.sleep(wait)
            self._last = time.monotonic()
            req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    return resp.read()
            except urllib.error.HTTPError as err:
                if err.code not in RETRY_STATUSES or attempt == attempts - 1:
                    raise
            except urllib.error.URLError:
                if attempt == attempts - 1:
                    raise
            self.sleep(2**attempt)  # 1, 2, 4, 8 s
        raise AssertionError("unreachable")


# --- Fetch -----------------------------------------------------------------


class IngestError(Exception):
    pass


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


INJECTED_SCRIPT = re.compile(
    rb'<script type="text/javascript"\s+src="/[^"<>]*"></script>(?=</body>\s*</html>\s*\Z)',
    re.IGNORECASE,
)


def strip_injected_script(body: bytes) -> bytes:
    """The filing without the script tag SEC.gov's web server adds before </body>.

    The tag's address changes every few days, so with it the same filing never has the
    same checksum for long. Only a tag in exactly that place and form is removed;
    any other difference still fails the checksum.
    """
    return INJECTED_SCRIPT.sub(b"", body)


def validate(filing: Filing, body: bytes) -> None:
    if len(body) < MIN_BYTES:
        raise IngestError(f"{filing.label}: only {len(body):,} bytes; not a full 10-K")
    if b"item 1a" not in body[:5_000_000].lower():
        raise IngestError(f"{filing.label}: no 'Item 1A' found; not a 10-K body")


def fetch_filing(
    filing: Filing, store: Store, get: Callable[[str], bytes]
) -> tuple[str, bool]:
    """Ensure the filing is in the store. Returns (sha256, downloaded)."""
    existing = store.read(filing.key)
    if (
        existing is not None
        and filing.sha256
        and sha256(strip_injected_script(existing)) == filing.sha256
    ):
        return filing.sha256, False

    body = strip_injected_script(get(filing.url))
    validate(filing, body)
    digest = sha256(body)
    if filing.sha256 and digest != filing.sha256:
        raise IngestError(
            f"{filing.label}: EDGAR served bytes that differ from the locked checksum; "
            "investigate before changing the manifest"
        )
    store.write(filing.key, body)
    return digest, True


# --- Database --------------------------------------------------------------

UPSERT_DOCUMENT = """
INSERT INTO documents (ticker, company, cik, fiscal_year, period_end, filed,
                       accession, sec_url, sha256, raw_uri)
VALUES (%(ticker)s, %(company)s, %(cik)s, %(fiscal_year)s, %(period_end)s, %(filed)s,
        %(accession)s, %(url)s, %(sha256)s, %(raw_uri)s)
ON CONFLICT (accession) DO UPDATE
   SET sha256 = EXCLUDED.sha256, raw_uri = EXCLUDED.raw_uri
 WHERE documents.sha256 IS DISTINCT FROM EXCLUDED.sha256
    OR documents.raw_uri IS DISTINCT FROM EXCLUDED.raw_uri
RETURNING id
"""


def register(conn: Any, filing: Filing, digest: str, raw_uri: str) -> bool:
    """Insert or update the documents row. Returns True if anything changed."""
    params = {**filing.__dict__, "sha256": digest, "raw_uri": raw_uri}
    return conn.execute(UPSERT_DOCUMENT, params).fetchone() is not None


def connect() -> Any:
    import psycopg

    url = os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit("Set DATABASE_URL, or pass --no-db to only download.")
    return psycopg.connect(url)


# --- CLI -------------------------------------------------------------------


def run(
    filings: Sequence[Filing],
    store: Store,
    get: Callable[[str], bytes],
    conn: Any = None,
    manifest: Path | None = MANIFEST,
) -> int:
    """Fetch, record checksums, register. Returns the number of failures."""
    failures, changed = 0, 0
    manifest_text = manifest.read_text() if manifest else None

    for f in filings:
        try:
            digest, downloaded = fetch_filing(f, store, get)
        except (IngestError, urllib.error.URLError) as err:
            print(f"{f.label}: FAILED {err}", file=sys.stderr)
            failures += 1
            continue

        if manifest_text is not None and f.sha256 is None:
            manifest_text = set_checksum(manifest_text, f.url, digest)
        if conn is not None and register(conn, f, digest, store.uri(f.key)):
            changed += 1
        print(
            f"{f.label}: {'downloaded' if downloaded else 'already stored'} -> {store.uri(f.key)}"
        )

    if manifest is not None and manifest_text is not None:
        manifest.write_text(manifest_text)
    if conn is not None:
        if changed:
            conn.execute("TRUNCATE answer_cache")  # cached answers may cite stale text
        conn.commit()
        print(f"documents table: {changed} row(s) added or updated")
    return failures


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rag_app.ingest.edgar")
    ap.add_argument(
        "--ticker", action="append", help="Limit to these tickers (repeatable)"
    )
    ap.add_argument("--no-db", action="store_true", help="Download only; skip Postgres")
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    args = ap.parse_args(argv)

    contact = os.environ.get("SEC_CONTACT", "")
    if "@" not in contact:
        raise SystemExit(
            'Set SEC_CONTACT, e.g. SEC_CONTACT="Your Name you@example.com"'
        )

    wanted = {t.upper() for t in args.ticker} if args.ticker else None
    filings = [
        f for f in load_manifest(args.manifest) if not wanted or f.ticker in wanted
    ]
    if not filings:
        raise SystemExit(f"No manifest entries match {sorted(wanted or [])}")

    store = store_from_uri(os.environ.get("RAG_RAW_STORE", DEFAULT_STORE))
    conn = None if args.no_db else connect()
    try:
        failures = run(filings, store, SecClient(contact).get, conn, args.manifest)
    finally:
        if conn is not None:
            conn.close()
    if failures:
        print(f"{failures} filing(s) failed", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
