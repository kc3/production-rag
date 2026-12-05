"""Tests for rag_app.retrieval.vector. The search tests need TEST_DATABASE_URL
(Postgres + pgvector, migrated with `alembic upgrade head`)."""

import asyncio
import os

import numpy as np
import pytest

from rag_app.retrieval import vector as V

URL = os.environ.get("TEST_DATABASE_URL")
DIM = 1024
MODEL, OTHER = "amazon.titan-embed-text-v2:0", "bge-m3"


def unit(*hot: int) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    for i in hot:
        v[i] = 1.0
    return v / np.linalg.norm(v)


def test_filters_params_normalise_case_and_empty():
    assert V.Filters().params() == {"tickers": None, "years": None, "items": None}
    p = V.Filters(tickers=("msft",), fiscal_years=(2025,), items=("1a",)).params()
    assert p == {"tickers": ["MSFT"], "years": [2025], "items": ["1A"]}


class FakeConn:
    def __init__(self, version):
        self.version = version

    async def execute(self, sql, *a):
        version = self.version

        class Cur:
            async def fetchone(self):
                return (version,) if version else None

        return Cur()


@pytest.mark.parametrize(
    ("version", "expected"),
    [("0.6.0", False), ("0.7.4", False), ("0.8.0", True), ("1.0.1", True)],
)
def test_iterative_scan_only_on_pgvector_08_plus(version, expected):
    assert asyncio.run(V._supports_iterative_scan(FakeConn(version))) is expected


def test_missing_extension_is_a_clear_error():
    with pytest.raises(RuntimeError, match="alembic upgrade head"):
        asyncio.run(V._supports_iterative_scan(FakeConn(None)))


# --- Postgres integration ---------------------------------------------------------

ROWS = [  # (ticker, year, item, text, hot dims)
    ("MSFT", 2025, "7", "Azure grew 34%", (0,)),
    ("MSFT", 2024, "7", "Azure grew 30%", (0, 1)),
    ("MSFT", 2025, "1A", "AI risk factor", (2,)),
    (
        "AAPL",
        2025,
        "7",
        "iPhone revenue",
        (0, 3, 4),
    ),  # cos 0.58, below "Azure grew 30%" at 0.71
    ("AAPL", 2024, "1", "Apple business", (4,)),
]


@pytest.fixture
def seeded():
    import psycopg
    from pgvector.psycopg import register_vector

    with psycopg.connect(URL) as conn:
        register_vector(conn)
        conn.execute("DELETE FROM documents")
        for n, (ticker, year, item, text, hot) in enumerate(ROWS):
            doc = conn.execute(
                "INSERT INTO documents (ticker, company, cik, fiscal_year, period_end, filed, accession, sec_url) "
                "VALUES (%s, %s, 1, %s, '2025-01-01', '2025-01-01', %s, 'u') "
                "ON CONFLICT (ticker, fiscal_year) DO UPDATE SET company = EXCLUDED.company RETURNING id",
                (ticker, ticker, year, f"acc-{ticker}-{year}"),
            ).fetchone()[0]
            cid = conn.execute(
                "INSERT INTO chunks (document_id, chunker, ticker, fiscal_year, item, heading, position, text, "
                "token_count, content_hash) VALUES (%s, 'section-800', %s, %s, %s, 'h', %s, %s, 3, repeat('a', 64)) "
                "RETURNING id",
                (doc, ticker, year, item, n, text),
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO chunk_embeddings (chunk_id, embedding_model, embedding) VALUES (%s, %s, %s)",
                (cid, MODEL, unit(*hot)),
            )
            # A second model whose vectors all point at the query: must never leak into MODEL's results.
            conn.execute(
                "INSERT INTO chunk_embeddings (chunk_id, embedding_model, embedding) VALUES (%s, %s, %s)",
                (cid, OTHER, unit(0)),
            )
        conn.commit()
    yield
    with psycopg.connect(URL) as conn:
        conn.execute("DELETE FROM documents")
        conn.commit()


def search(**kw):
    import psycopg

    async def go():
        async with await psycopg.AsyncConnection.connect(URL) as conn:
            return await V.dense_search(conn, unit(0), kw.pop("model", MODEL), **kw)

    return asyncio.run(go())


@pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")
def test_ranks_by_cosine_and_respects_k(seeded):
    hits = search(k=3)
    assert [h.text for h in hits] == [
        "Azure grew 34%",
        "Azure grew 30%",
        "iPhone revenue",
    ]
    assert hits[0].score == pytest.approx(1.0)
    assert hits[0].score >= hits[1].score >= hits[2].score


@pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")
def test_filters_by_ticker_year_and_item(seeded):
    assert {h.ticker for h in search(filters=V.Filters(tickers=("aapl",)))} == {"AAPL"}
    assert [
        h.text
        for h in search(filters=V.Filters(tickers=("MSFT",), fiscal_years=(2024,)))
    ] == ["Azure grew 30%"]
    assert [h.text for h in search(filters=V.Filters(items=("1A",)))] == [
        "AI risk factor"
    ]
    assert search(filters=V.Filters(tickers=("NVDA",))) == []


@pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")
def test_models_and_chunkers_are_isolated(seeded):
    assert len(search(k=10)) == len(
        ROWS
    )  # one vector per chunk for MODEL, never OTHER's copies
    assert all(h.score == pytest.approx(1.0) for h in search(model=OTHER, k=10))
    assert search(chunker="section-800-nohdr") == []
