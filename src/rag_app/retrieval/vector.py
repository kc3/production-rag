"""Dense retrieval: nearest chunks to a question in pgvector, with metadata filters.

    python -m rag_app.retrieval.vector "How fast did Azure grow?" --ticker MSFT --year 2025

Search is always scoped to one embedding model and one chunk set (`chunker`), so
vectors from different models are never compared. Ticker, fiscal-year and Item
filters are applied in SQL. On pgvector 0.8+, `hnsw.iterative_scan` keeps
scanning the HNSW index until enough rows pass the filters, so a filtered query
still returns a full top k instead of a few survivors of an unfiltered top k.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from rag_app.ingest.chunking import CHUNKER

DEFAULT_K = 20
EF_SEARCH = 100  # HNSW candidate list size; higher = better recall, slower

SEARCH_SQL = """
SELECT c.id, c.ticker, c.fiscal_year, c.item, c.heading, c.text,
       1 - (e.embedding <=> %(q)s) AS score
  FROM chunk_embeddings e
  JOIN chunks c ON c.id = e.chunk_id
 WHERE e.embedding_model = %(model)s
   AND c.chunker = %(chunker)s
   AND (%(tickers)s::text[] IS NULL OR c.ticker = ANY(%(tickers)s::text[]))
   AND (%(years)s::smallint[] IS NULL OR c.fiscal_year = ANY(%(years)s::smallint[]))
   AND (%(items)s::text[] IS NULL OR c.item = ANY(%(items)s::text[]))
 ORDER BY e.embedding <=> %(q)s
 LIMIT %(k)s
"""


@dataclass(frozen=True)
class Filters:
    tickers: tuple[str, ...] | None = None
    fiscal_years: tuple[int, ...] | None = None
    items: tuple[str, ...] | None = None

    def params(self) -> dict[str, Any]:
        return {
            "tickers": [t.upper() for t in self.tickers] if self.tickers else None,
            "years": list(self.fiscal_years) if self.fiscal_years else None,
            "items": [i.upper() for i in self.items] if self.items else None,
        }


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    ticker: str
    fiscal_year: int
    item: str | None
    heading: str | None
    text: str
    score: float  # cosine similarity, 1 = identical direction


async def _supports_iterative_scan(conn: Any) -> bool:
    """pgvector added hnsw.iterative_scan in 0.8.0; older versions reject the setting."""
    row = await (
        await conn.execute(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
        )
    ).fetchone()
    if not row:
        raise RuntimeError("pgvector is not installed; run `alembic upgrade head`")
    major, minor, *_ = (int(p) for p in row[0].split("."))
    return (major, minor) >= (0, 8)


async def dense_search(
    conn: Any,
    query: np.ndarray,
    embedding_model: str,
    chunker: str = CHUNKER,
    k: int = DEFAULT_K,
    filters: Filters | None = None,
    ef_search: int = EF_SEARCH,
) -> list[Hit]:
    """Top-k chunks by cosine similarity. `conn` is a psycopg AsyncConnection."""
    from pgvector.psycopg import register_vector_async

    await register_vector_async(conn)
    iterative = await _supports_iterative_scan(conn)
    params = {
        "q": np.asarray(query, dtype=np.float32),
        "model": embedding_model,
        "chunker": chunker,
        "k": k,
        **(filters or Filters()).params(),
    }
    async with conn.transaction():  # SET LOCAL lasts only for this query's transaction
        await conn.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)}")
        if iterative:
            await conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        rows = await (await conn.execute(SEARCH_SQL, params)).fetchall()
    # relaxed_order can return rows slightly out of order; restore exact ranking.
    hits = [Hit(r[0], r[1], r[2], r[3], r[4], r[5], float(r[6])) for r in rows]
    return sorted(hits, key=lambda h: h.score, reverse=True)


class VectorRetriever:
    """Embeds the question with the same model used for the chunks, then searches."""

    def __init__(self, conn: Any, embedder: Any, chunker: str = CHUNKER) -> None:
        self.conn, self.embedder, self.chunker = conn, embedder, chunker

    async def search(
        self, question: str, k: int = DEFAULT_K, filters: Filters | None = None
    ) -> list[Hit]:
        query = await self.embedder.embed_query(question)
        return await dense_search(
            self.conn, query, self.embedder.model, self.chunker, k, filters
        )


async def _cli(args: argparse.Namespace) -> None:
    import psycopg

    from rag_app.providers.embed import get_embedder

    url = os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit(
            "Set DATABASE_URL, e.g. postgresql://rag:rag@localhost:5432/rag"
        )
    filters = Filters(
        tickers=tuple(args.ticker) if args.ticker else None,
        fiscal_years=tuple(args.year) if args.year else None,
        items=tuple(args.item) if args.item else None,
    )
    embedder = get_embedder(args.embedder)
    async with await psycopg.AsyncConnection.connect(url) as conn:
        started = time.perf_counter()
        hits = await VectorRetriever(conn, embedder, args.chunker).search(
            args.question, args.k, filters
        )
        ms = (time.perf_counter() - started) * 1000
    print(
        f"{len(hits)} hit(s) in {ms:.0f} ms ({embedder.model}, chunker {args.chunker})\n"
    )
    for n, h in enumerate(hits, 1):
        body = h.text.split("\n\n", 1)[-1].replace("\n", " ")
        print(
            f"{n:2}. {h.score:.3f}  {h.ticker} FY{h.fiscal_year} Item {h.item}  [{h.chunk_id}]"
        )
        print(f"    {(h.heading or '')[:90]}")
        print(f"    {body[:160]}...\n")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rag_app.retrieval.vector")
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=6)
    ap.add_argument("--ticker", action="append")
    ap.add_argument("--year", type=int, action="append")
    ap.add_argument("--item", action="append", help="1, 1A or 7")
    ap.add_argument("--embedder", help='Defaults to RAG_EMBEDDER, e.g. "ollama:bge-m3"')
    ap.add_argument("--chunker", default=CHUNKER)
    asyncio.run(_cli(ap.parse_args(argv)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
