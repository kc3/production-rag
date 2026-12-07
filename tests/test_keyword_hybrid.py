"""Tests for keyword search (Postgres full text) and hybrid RRF fusion.

RRF tests are offline. Search tests need TEST_DATABASE_URL (Postgres + pgvector,
migrated with `alembic upgrade head`); they replace all rows in that database.
"""

import asyncio
import os

import numpy as np
import pytest

from rag_app.retrieval import hybrid as H
from rag_app.retrieval.keyword import keyword_search
from rag_app.retrieval.vector import Filters, Hit

URL = os.environ.get("TEST_DATABASE_URL")
needs_db = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")
MODEL = "fake-embed"


def hit(cid: int) -> Hit:
    return Hit(cid, "MSFT", 2025, "7", None, f"chunk {cid}", 0.0)


# --- RRF (offline) -------------------------------------------------------------------


def test_rrf_rewards_agreement_between_rankings():
    fused = H.rrf({"dense": [hit(1), hit(2), hit(3)], "keyword": [hit(3), hit(4)]})
    assert [f.hit.chunk_id for f in fused] == [3, 1, 2, 4]  # 3 is in both lists
    top = fused[0]
    assert top.ranks == {"dense": 3, "keyword": 1}
    assert top.score == pytest.approx(1 / 63 + 1 / 61)
    assert fused[1].keyword_rank is None and fused[1].dense_rank == 1


def test_rrf_ties_break_toward_better_single_rank():
    fused = H.rrf({"dense": [hit(1), hit(2)], "keyword": [hit(2), hit(1)]})
    assert fused[0].score == pytest.approx(fused[1].score)
    assert [f.hit.chunk_id for f in fused] == [
        1,
        2,
    ]  # equal scores: lower chunk id among best rank 1


def test_rrf_handles_empty_lists():
    assert H.rrf({"dense": [], "keyword": []}) == []
    assert [f.hit.chunk_id for f in H.rrf({"dense": [hit(7)], "keyword": []})] == [7]


# --- Postgres integration ---------------------------------------------------------------

CHUNKS = [  # ticker, year, text
    (
        "META",
        2025,
        "Headcount was 78,865 as of December 31, 2025, an increase of 6% year-over-year.",
    ),
    (
        "META",
        2024,
        "Headcount was 74,067 as of December 31, 2024, an increase of 10% year-over-year.",
    ),
    (
        "META",
        2025,
        "Advertising revenue grew because ad impressions increased across our apps.",
    ),
    (
        "WMT",
        2025,
        "We employ approximately 2.1 million associates as of January 31, 2025.",
    ),
    ("JPM", 2025, "JPMorganChase reported net income of $57.0 billion for 2025."),
]


def unit(i: int) -> np.ndarray:
    v = np.zeros(1024, dtype=np.float32)
    v[i] = 1.0
    return v


class FakeEmbedder:
    """Every query points at chunk 2 ("Advertising revenue..."): dense alone gets headcount questions wrong."""

    model = MODEL

    async def embed_query(self, text):
        return unit(2)


@pytest.fixture
def seeded():
    import psycopg
    from pgvector.psycopg import register_vector

    with psycopg.connect(URL) as conn:
        register_vector(conn)
        conn.execute("DELETE FROM documents")
        ids = []
        for n, (ticker, year, text) in enumerate(CHUNKS):
            doc = conn.execute(
                "INSERT INTO documents (ticker, company, cik, fiscal_year, period_end, filed, accession, sec_url) "
                "VALUES (%s, %s, 1, %s, '2025-01-01', '2025-01-01', %s, 'u') "
                "ON CONFLICT (ticker, fiscal_year) DO UPDATE SET company = EXCLUDED.company RETURNING id",
                (ticker, ticker, year, f"acc-{ticker}-{year}"),
            ).fetchone()[0]
            cid = conn.execute(
                "INSERT INTO chunks (document_id, chunker, ticker, fiscal_year, item, position, text, token_count, "
                "content_hash) VALUES (%s, 'section-800', %s, %s, '7', %s, %s, 9, repeat('a', 64)) RETURNING id",
                (doc, ticker, year, n, text),
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO chunk_embeddings (chunk_id, embedding_model, embedding) VALUES (%s, %s, %s)",
                (cid, MODEL, unit(n)),
            )
            ids.append(cid)
        conn.commit()
    yield ids
    with psycopg.connect(URL) as conn:
        conn.execute("DELETE FROM documents")
        conn.commit()


def kw(question, filters=None, k=5):
    import psycopg

    async def go():
        async with await psycopg.AsyncConnection.connect(URL) as conn:
            return await keyword_search(conn, question, k=k, filters=filters)

    return asyncio.run(go())


@needs_db
def test_keyword_ors_words_so_natural_questions_match(seeded):
    hits = kw("What was Meta's headcount at the end of 2025?")
    assert hits, "an AND query would return nothing here"
    assert hits[0].text.startswith("Headcount was 78,865")  # matches headcount and 2025
    assert all(h.score > 0 for h in hits)


@needs_db
def test_keyword_respects_filters_and_chunker(seeded):
    assert {
        h.ticker
        for h in kw("headcount associates employees", Filters(tickers=("wmt",)))
    } == {"WMT"}
    assert [h.fiscal_year for h in kw("headcount", Filters(fiscal_years=(2024,)))] == [
        2024
    ]
    assert (
        kw("the of and what") == []
    )  # only stop-words: no lexemes, no matches, no error


@needs_db
def test_keyword_handles_punctuation_and_figures(seeded):
    hits = kw("JPMorganChase net income $57.0 billion")
    assert hits and hits[0].ticker == "JPM"


@needs_db
def test_hybrid_fuses_dense_and_keyword_concurrently(seeded):
    async def go():
        pool = await H.open_pool(URL, max_size=2)
        try:
            return await H.HybridRetriever(pool, FakeEmbedder()).search(
                "Meta headcount 2025", k=5
            )
        finally:
            await pool.close()

    fused = asyncio.run(go())
    texts = [f.hit.text for f in fused]
    assert texts[0].startswith(
        "Headcount was 78,865"
    )  # keyword #1 beats the misleading dense #1
    advertising = next(f for f in fused if f.hit.text.startswith("Advertising"))
    assert advertising.dense_rank == 1
    assert fused[0].keyword_rank == 1
