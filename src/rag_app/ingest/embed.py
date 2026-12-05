"""Ingest step 3: embed chunks that have no vector yet for the chosen model.

    python -m rag_app.ingest.embed                                  # Titan V2, chunker section-800
    python -m rag_app.ingest.embed --embedder ollama:bge-m3         # local model
    python -m rag_app.ingest.embed --chunker section-800-nohdr      # another chunk set

Resumable: each batch is committed as it finishes, and only chunks without a
vector for this model are selected, so an interrupted run picks up where it stopped.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from collections.abc import Sequence
from typing import Any

from rag_app.ingest.chunking import CHUNKER
from rag_app.providers.embed import KNOWN_MODELS, Embedder, get_embedder

MISSING_SQL = """
SELECT c.id, c.text, c.token_count
  FROM chunks c
  LEFT JOIN chunk_embeddings e ON e.chunk_id = c.id AND e.embedding_model = %(model)s
 WHERE e.chunk_id IS NULL AND c.chunker = %(chunker)s
   AND (%(tickers)s::text[] IS NULL OR c.ticker = ANY(%(tickers)s::text[]))
 ORDER BY c.id
"""


def pending(
    conn: Any, model: str, chunker: str, tickers: Sequence[str] | None
) -> list[tuple]:
    params = {
        "model": model,
        "chunker": chunker,
        "tickers": list(tickers) if tickers else None,
    }
    return conn.execute(MISSING_SQL, params).fetchall()


async def embed_pending(
    conn: Any,
    embedder: Embedder,
    chunker: str = CHUNKER,
    tickers: Sequence[str] | None = None,
    batch_size: int = 64,
    log: Any = print,
) -> int:
    """Embed and store every chunk missing a vector for embedder.model. Returns the count."""
    from pgvector.psycopg import register_vector

    register_vector(conn)
    rows = pending(conn, embedder.model, chunker, tickers)
    limit = KNOWN_MODELS.get(embedder.model, {}).get("max_tokens")
    if limit and rows and max(r[2] for r in rows) > limit:
        over = sum(1 for r in rows if r[2] > limit)
        log(
            f"WARNING: {over} chunk(s) exceed {embedder.model}'s {limit}-token window and will be truncated"
        )

    done, started = 0, time.monotonic()
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        vectors = await embedder.embed_documents([r[1] for r in batch])
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunk_embeddings (chunk_id, embedding_model, embedding) "
                "VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                [
                    (r[0], embedder.model, v)
                    for r, v in zip(batch, vectors, strict=True)
                ],
            )
        conn.commit()
        done += len(batch)
        rate = done / max(time.monotonic() - started, 1e-9)
        log(f"  {done}/{len(rows)} chunks embedded ({rate:.0f}/s)")
    return done


def main(argv: Sequence[str] | None = None) -> int:
    from rag_app.ingest.edgar import connect

    ap = argparse.ArgumentParser(prog="rag_app.ingest.embed")
    ap.add_argument(
        "--embedder",
        help='e.g. "bedrock:amazon.titan-embed-text-v2:0" or "ollama:bge-m3"',
    )
    ap.add_argument("--chunker", default=CHUNKER)
    ap.add_argument(
        "--ticker", action="append", help="Limit to these tickers (repeatable)"
    )
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args(argv)

    embedder = get_embedder(args.embedder)
    tickers = [t.upper() for t in args.ticker] if args.ticker else None
    conn = connect()
    try:
        todo = len(pending(conn, embedder.model, args.chunker, tickers))
        print(
            f"{todo} chunk(s) to embed with {embedder.model} (chunker {args.chunker})"
        )
        n = asyncio.run(
            embed_pending(conn, embedder, args.chunker, tickers, args.batch_size)
        )
        total = conn.execute(
            "SELECT count(*) FROM chunk_embeddings e JOIN chunks c ON c.id = e.chunk_id "
            "WHERE e.embedding_model = %s AND c.chunker = %s",
            (embedder.model, args.chunker),
        ).fetchone()[0]
        print(
            f"Embedded {n} chunk(s); {total} vectors stored for this model and chunker"
        )
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
