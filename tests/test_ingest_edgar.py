"""Tests for rag_app.ingest.edgar. Offline except the last test, which needs TEST_DATABASE_URL."""

import io
import os
from datetime import date

import pytest

from rag_app.ingest import edgar

BODY = b"<html>" + b"x" * 150_000 + b"<p>Item 1A. Risk Factors</p></html>"


def filing(sha=None, **kw):
    base = {
        "ticker": "MSFT",
        "company": "MICROSOFT CORP",
        "cik": 789019,
        "fiscal_year": 2025,
        "period_end": date(2025, 6, 30),
        "filed": date(2025, 7, 30),
        "accession": "0000950170-25-100235",
        "url": "https://www.sec.gov/Archives/edgar/data/789019/x/msft-20250630.htm",
        "sha256": sha,
    }
    return edgar.Filing(**{**base, **kw})


MANIFEST = """# test manifest
filings:
  - ticker: MSFT
    company: "MICROSOFT CORP"
    cik: 789019
    fiscal_year: 2025
    period_end: "2025-06-30"
    filed: "2025-07-30"
    accession: "0000950170-25-100235"
    url: "https://www.sec.gov/Archives/edgar/data/789019/x/msft-20250630.htm"
    sha256: null
"""


def test_load_manifest_and_set_checksum(tmp_path):
    path = tmp_path / "corpus.yaml"
    path.write_text(MANIFEST)
    [f] = edgar.load_manifest(path)
    assert f == filing()
    assert f.key == "MSFT/2025/10-K.htm"

    updated = edgar.set_checksum(MANIFEST, f.url, "ab" * 32)
    assert f'sha256: "{"ab" * 32}"' in updated
    assert updated.startswith("# test manifest")  # comments survive


def test_fetch_downloads_validates_and_skips_when_checksum_matches(tmp_path):
    store = edgar.LocalStore(tmp_path)
    calls = []

    def get(url):
        calls.append(url)
        return BODY

    digest, downloaded = edgar.fetch_filing(filing(), store, get)
    assert downloaded and digest == edgar.sha256(BODY)
    assert (tmp_path / "MSFT/2025/10-K.htm").read_bytes() == BODY

    digest2, downloaded2 = edgar.fetch_filing(filing(sha=digest), store, get)
    assert (digest2, downloaded2) == (digest, False)
    assert len(calls) == 1  # second call served from the store


def served(day, body=BODY):
    """The page as SEC.gov serves it: with a script tag whose address changes."""
    tag = f'<script type="text/javascript"  src="/{day}/kY04"></script>'.encode()
    return body.replace(b"</html>", b"</body></html>\n").replace(
        b"</body>", tag + b"</body>"
    )


def test_the_script_sec_gov_adds_does_not_change_the_checksum(tmp_path):
    store = edgar.LocalStore(tmp_path)
    digest, _ = edgar.fetch_filing(filing(), store, lambda url: served("monday"))
    saved = tmp_path / "MSFT/2025/10-K.htm"
    assert b"<script" not in saved.read_bytes()

    # Another day's tag: same filing, downloaded again or already stored with the tag.
    locked = filing(sha=digest)
    saved.unlink()
    assert edgar.fetch_filing(locked, store, lambda url: served("friday"))[1] is True
    saved.write_bytes(served("sunday"))
    assert edgar.fetch_filing(locked, store, lambda url: b"unused")[1] is False


def test_only_that_tag_in_that_place_is_removed():
    page = served("monday")
    for other in (
        page.replace(b"/monday/kY04", b"https://example.com/x.js"),
        page.replace(b"</script></body>", b"alert(1)</script></body>"),
        page.replace(b"</script></body>", b"</script><p>restated</p></body>"),
    ):
        assert edgar.strip_injected_script(other) == other


def test_fetch_rejects_checksum_drift_and_non_10k(tmp_path):
    store = edgar.LocalStore(tmp_path)
    with pytest.raises(edgar.IngestError, match="differ from the locked checksum"):
        edgar.fetch_filing(filing(sha="0" * 64), store, lambda url: BODY)
    with pytest.raises(edgar.IngestError, match="not a full 10-K"):
        edgar.fetch_filing(filing(), store, lambda url: b"tiny")
    with pytest.raises(edgar.IngestError, match="Item 1A"):
        edgar.fetch_filing(filing(), store, lambda url: b"y" * 200_000)
    assert not (tmp_path / "MSFT").exists()  # nothing written on failure


class FakeS3:
    class exceptions:
        class NoSuchKey(Exception):
            pass

    def __init__(self):
        self.objects = {}

    def put_object(self, Bucket, Key, Body, ContentType):
        self.objects[(Bucket, Key)] = Body

    def get_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise self.exceptions.NoSuchKey()
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}


def test_s3_store_round_trip():
    s3 = FakeS3()
    store = edgar.S3Store("rag-raw", "raw/", client=s3)
    assert store.read("MSFT/2025/10-K.htm") is None
    store.write("MSFT/2025/10-K.htm", b"abc")
    assert s3.objects[("rag-raw", "raw/MSFT/2025/10-K.htm")] == b"abc"
    assert store.read("MSFT/2025/10-K.htm") == b"abc"
    assert store.uri("MSFT/2025/10-K.htm") == "s3://rag-raw/raw/MSFT/2025/10-K.htm"


def test_store_from_uri():
    assert isinstance(edgar.store_from_uri("data/raw"), edgar.LocalStore)


def test_sec_client_retries_429_then_succeeds(monkeypatch):
    import urllib.error

    attempts, sleeps = [], []

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout):
        attempts.append(req.get_header("User-agent"))
        if len(attempts) < 3:
            raise urllib.error.HTTPError(req.full_url, 429, "slow down", {}, None)
        return Resp(b"ok")

    monkeypatch.setattr(edgar.urllib.request, "urlopen", urlopen)
    client = edgar.SecClient("Your Name you@example.com", sleep=sleeps.append)
    assert client.get("https://www.sec.gov/x") == b"ok"
    assert attempts == ["production-rag Your Name you@example.com"] * 3
    assert 1 in sleeps and 2 in sleeps  # exponential backoff


def test_run_writes_manifest_checksums(tmp_path):
    path = tmp_path / "corpus.yaml"
    path.write_text(MANIFEST)
    store = edgar.LocalStore(tmp_path / "raw")
    failures = edgar.run(
        edgar.load_manifest(path), store, lambda url: BODY, conn=None, manifest=path
    )
    assert failures == 0
    assert edgar.load_manifest(path)[0].sha256 == edgar.sha256(BODY)


@pytest.mark.skipif(
    not os.environ.get("TEST_DATABASE_URL"), reason="TEST_DATABASE_URL not set"
)
def test_register_upserts_documents_and_clears_cache(tmp_path):
    import psycopg

    with psycopg.connect(os.environ["TEST_DATABASE_URL"]) as conn:
        conn.execute("DELETE FROM documents")
        conn.execute(
            "INSERT INTO answer_cache (query_hash, profile, answer, citations) "
            "VALUES (repeat('a', 64), 'p', 'x', '[]')"
        )
        store = edgar.LocalStore(tmp_path)
        f = filing()
        assert edgar.run([f], store, lambda url: BODY, conn=conn, manifest=None) == 0
        row = conn.execute(
            "SELECT ticker, fiscal_year, sha256, raw_uri FROM documents"
        ).fetchone()
        assert row[:3] == ("MSFT", 2025, edgar.sha256(BODY))
        assert row[3].endswith("MSFT/2025/10-K.htm")
        assert conn.execute("SELECT count(*) FROM answer_cache").fetchone()[0] == 0

        # Re-running with nothing changed is a no-op
        assert not edgar.register(conn, f, edgar.sha256(BODY), store.uri(f.key))
        conn.execute("DELETE FROM documents")
        conn.commit()
