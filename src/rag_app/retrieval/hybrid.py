"""Hybrid retrieval: dense and keyword search run concurrently, fused with Reciprocal Rank Fusion.

    python -m rag_app.retrieval.hybrid "How fast did Azure grow?" --ticker MSFT --year 2025
    python -m rag_app.retrieval.hybrid "How did AWS growth in 2025 compare with 2024?" --extract

RRF (Cormack et al., 2009) scores each chunk by summing 1 / (k + rank) over the
rankings it appears in, with k = 60. It uses ranks only, so cosine similarity and
full-text scores never need to be put on a common scale, and there is no weight
to tune. Each fused hit keeps its dense and keyword ranks, which shows which
search found it.

The two searches need separate connections to run at the same time, so the
retriever takes a psycopg_pool.AsyncConnectionPool (see `open_pool`).
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import os
import sys
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from rag_app.ingest.chunking import CHUNKER
from rag_app.retrieval.filters import extract_filters, split_entities
from rag_app.retrieval.keyword import keyword_search
from rag_app.retrieval.vector import DEFAULT_K, Filters, Hit, dense_search
from rag_app.telemetry import set_attrs, span

RRF_K = 60
DEPTH = 20  # candidates taken from each search before fusion


@dataclass(frozen=True)
class FusedHit:
    hit: Hit
    score: float  # RRF score
    ranks: dict[
        str, int
    ]  # e.g. {"dense": 1, "keyword": 4}; a missing key = not found by that search

    @property
    def dense_rank(self) -> int | None:
        return self.ranks.get("dense")

    @property
    def keyword_rank(self) -> int | None:
        return self.ranks.get("keyword")


def rrf(rankings: Mapping[str, Sequence[Hit]], k: int = RRF_K) -> list[FusedHit]:
    """Fuse ranked lists by Reciprocal Rank Fusion. Ties break toward the better best rank."""
    scores: dict[int, float] = {}
    ranks: dict[int, dict[str, int]] = {}
    hits: dict[int, Hit] = {}
    for source, ranked in rankings.items():
        for rank, h in enumerate(ranked, 1):
            scores[h.chunk_id] = scores.get(h.chunk_id, 0.0) + 1.0 / (k + rank)
            ranks.setdefault(h.chunk_id, {})[source] = rank
            hits.setdefault(h.chunk_id, h)
    fused = [FusedHit(hits[c], scores[c], ranks[c]) for c in scores]
    return sorted(
        fused, key=lambda f: (-f.score, min(f.ranks.values()), f.hit.chunk_id)
    )


def interleave(rankings: Sequence[Sequence[Any]], k: int) -> list[Any]:
    """Round-robin merge (rank 1 of each list, then rank 2, ...), skipping duplicate chunks.

    Used for multi-entity questions so every company or year gets a slot near the top,
    whichever search happens to have the higher scores.
    """

    def chunk_id(x: Any) -> int:  # Hit, or a wrapper with .hit (FusedHit, RerankedHit)
        return getattr(x, "hit", x).chunk_id

    out: list[Any] = []
    seen: set[int] = set()
    for row in itertools.zip_longest(*rankings):
        for x in row:
            if x is not None and chunk_id(x) not in seen:
                seen.add(chunk_id(x))
                out.append(x)
    return out[:k]


async def search_per_entity(
    search: Callable[[str, int, Filters | None], Awaitable[Sequence[Any]]],
    question: str,
    k: int,
    filters: Filters | None,
) -> list[Any]:
    """One search per (company, year) pair when the question names several, merged by
    interleaving; otherwise a single search. Works with any retriever's `search`."""
    entities = split_entities(filters)
    if not entities:
        return list(await search(question, k, filters))
    # A reranking retriever scores all entities' candidates in one call (see rerank.py).
    batched = getattr(getattr(search, "__self__", None), "search_entities", None)
    if batched is not None:
        return list(await batched(question, k, entities))
    rankings = await asyncio.gather(*(search(question, k, e) for e in entities))
    return interleave(rankings, k)


async def open_pool(url: str | None = None, max_size: int = 4) -> Any:
    """An open async connection pool with pgvector types registered on every connection."""
    from pgvector.psycopg import register_vector_async
    from psycopg_pool import AsyncConnectionPool

    url = url or os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit(
            "Set DATABASE_URL, e.g. postgresql://rag:rag@localhost:5432/rag"
        )
    pool = AsyncConnectionPool(
        url, min_size=1, max_size=max_size, configure=register_vector_async, open=False
    )
    await pool.open()
    return pool


class HybridRetriever:
    """Dense (embed + pgvector) and keyword (full text) searches in parallel, fused with RRF."""

    def __init__(
        self,
        pool: Any,
        embedder: Any,
        chunker: str = CHUNKER,
        depth: int = DEPTH,
        rrf_k: int = RRF_K,
    ) -> None:
        self.pool, self.embedder, self.chunker = pool, embedder, chunker
        self.depth, self.rrf_k = depth, rrf_k

    async def _dense(self, question: str, filters: Filters | None) -> list[Hit]:
        with span(
            "retrieve.dense", **{"rag.embedding_model": self.embedder.model}
        ) as s:
            with span("embed.query", **{"gen_ai.request.model": self.embedder.model}):
                query = await self.embedder.embed_query(question)
            async with self.pool.connection() as conn:
                hits = await dense_search(
                    conn, query, self.embedder.model, self.chunker, self.depth, filters
                )
            set_attrs(s, **{"rag.hits": len(hits)})
            return hits

    async def _keyword(self, question: str, filters: Filters | None) -> list[Hit]:
        with span("retrieve.keyword") as s:
            async with self.pool.connection() as conn:
                hits = await keyword_search(
                    conn, question, self.chunker, self.depth, filters
                )
            set_attrs(s, **{"rag.hits": len(hits)})
            return hits

    async def search(
        self, question: str, k: int = DEFAULT_K, filters: Filters | None = None
    ) -> list[FusedHit]:
        attrs = {
            "rag.filter.tickers": filters.tickers if filters else None,
            "rag.filter.fiscal_years": filters.fiscal_years if filters else None,
            "rag.chunker": self.chunker,
        }
        with span("retrieve.hybrid", **attrs) as s:
            dense, keyword = await asyncio.gather(  # dense embeds while keyword queries
                self._dense(question, filters), self._keyword(question, filters)
            )
            fused = rrf({"dense": dense, "keyword": keyword}, self.rrf_k)[:k]
            set_attrs(s, **{"rag.hits": len(fused)})
            return fused


async def _cli(args: argparse.Namespace) -> None:
    from rag_app.providers.embed import get_embedder

    filters = Filters(
        tickers=tuple(args.ticker) if args.ticker else None,
        fiscal_years=tuple(args.year) if args.year else None,
        items=tuple(args.item) if args.item else None,
    )
    if args.extract:
        filters = extract_filters(args.question)
        print(
            f"Extracted filters: tickers={filters.tickers} years={filters.fiscal_years}"
        )
        entities = split_entities(filters)
        if entities:
            print(
                f"One search per entity: {[(e.tickers, e.fiscal_years) for e in entities]}"
            )
    embedder = get_embedder(args.embedder)
    pool = await open_pool()
    try:
        retriever = HybridRetriever(pool, embedder, args.chunker)
        started = time.perf_counter()
        hits = await search_per_entity(retriever.search, args.question, args.k, filters)
        ms = (time.perf_counter() - started) * 1000
    finally:
        await pool.close()
    print(
        f"{len(hits)} hit(s) in {ms:.0f} ms ({embedder.model} + full text, chunker {args.chunker})\n"
    )
    for n, f in enumerate(hits, 1):
        h = f.hit
        body = h.text.split("\n\n", 1)[-1].replace("\n", " ")
        dense = f.dense_rank or "-"
        kw = f.keyword_rank or "-"
        print(
            f"{n:2}. rrf {f.score:.4f} (dense #{dense}, keyword #{kw})  {h.ticker} FY{h.fiscal_year} Item {h.item}"
        )
        print(f"    {(h.heading or '')[:90]}")
        print(f"    {body[:160]}...\n")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rag_app.retrieval.hybrid")
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=6)
    ap.add_argument("--ticker", action="append")
    ap.add_argument("--year", type=int, action="append")
    ap.add_argument("--item", action="append", help="1, 1A or 7")
    ap.add_argument(
        "--extract",
        action="store_true",
        help="Extract ticker/year filters from the question",
    )
    ap.add_argument("--embedder", help='Defaults to RAG_EMBEDDER, e.g. "ollama:bge-m3"')
    ap.add_argument("--chunker", default=CHUNKER)
    asyncio.run(_cli(ap.parse_args(argv)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
