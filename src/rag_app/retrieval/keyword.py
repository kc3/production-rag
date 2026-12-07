"""Keyword retrieval: Postgres full-text search over chunks.tsv, with metadata filters.

    python -m rag_app.retrieval.keyword "What was Meta's headcount?" --ticker META

The question's significant words (stemmed, stop-words removed) are OR-ed into one
tsquery, and matches are ranked with ts_rank (term frequency). OR matters:
websearch_to_tsquery and plainto_tsquery AND every word, so a natural-language
question matches almost nothing. ts_rank beat ts_rank_cd on the golden set
(hit@6 0.54 vs 0.29): cover density suits short phrase queries, not a long OR of
scattered words. This is not BM25 (no corpus-wide IDF); hybrid retrieval fuses by
rank, so the score scale does not matter. See docs/decisions.md.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from collections.abc import Sequence
from typing import Any

from rag_app.ingest.chunking import CHUNKER
from rag_app.retrieval.vector import DEFAULT_K, Filters, Hit

# The question goes through the same 'english' parser and stemmer as chunks.tsv.
# Its lexemes are already stemmed, so the OR query is built with the 'simple'
# config (lowercase only) to avoid stemming them twice; quote_literal keeps any
# punctuation inside a lexeme from being read as tsquery syntax.
KEYWORD_SQL = """
WITH q AS (
  SELECT to_tsquery('simple', coalesce(string_agg(quote_literal(lexeme), ' | '), '')) AS query
    FROM unnest(tsvector_to_array(to_tsvector('english', %(question)s))) AS lexeme
)
SELECT c.id, c.ticker, c.fiscal_year, c.item, c.heading, c.text,
       ts_rank(c.tsv, q.query) AS score
  FROM chunks c, q
 WHERE c.chunker = %(chunker)s
   AND c.tsv @@ q.query
   AND (%(tickers)s::text[] IS NULL OR c.ticker = ANY(%(tickers)s::text[]))
   AND (%(years)s::smallint[] IS NULL OR c.fiscal_year = ANY(%(years)s::smallint[]))
   AND (%(items)s::text[] IS NULL OR c.item = ANY(%(items)s::text[]))
 ORDER BY score DESC, c.id
 LIMIT %(k)s
"""


async def keyword_search(
    conn: Any,
    question: str,
    chunker: str = CHUNKER,
    k: int = DEFAULT_K,
    filters: Filters | None = None,
) -> list[Hit]:
    """Top-k chunks by full-text rank. `conn` is a psycopg AsyncConnection."""
    params = {
        "question": question,
        "chunker": chunker,
        "k": k,
        **(filters or Filters()).params(),
    }
    rows = await (await conn.execute(KEYWORD_SQL, params)).fetchall()
    return [Hit(r[0], r[1], r[2], r[3], r[4], r[5], float(r[6])) for r in rows]


async def _cli(args: argparse.Namespace) -> None:
    import psycopg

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
    async with await psycopg.AsyncConnection.connect(url) as conn:
        started = time.perf_counter()
        hits = await keyword_search(conn, args.question, args.chunker, args.k, filters)
        ms = (time.perf_counter() - started) * 1000
    print(f"{len(hits)} hit(s) in {ms:.0f} ms (chunker {args.chunker})\n")
    for n, h in enumerate(hits, 1):
        body = h.text.split("\n\n", 1)[-1].replace("\n", " ")
        print(
            f"{n:2}. {h.score:.4f}  {h.ticker} FY{h.fiscal_year} Item {h.item}  [{h.chunk_id}]"
        )
        print(f"    {(h.heading or '')[:90]}")
        print(f"    {body[:160]}...\n")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rag_app.retrieval.keyword")
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=6)
    ap.add_argument("--ticker", action="append")
    ap.add_argument("--year", type=int, action="append")
    ap.add_argument("--item", action="append", help="1, 1A or 7")
    ap.add_argument("--chunker", default=CHUNKER)
    asyncio.run(_cli(ap.parse_args(argv)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
