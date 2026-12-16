"""The API's Postgres tables: answer_cache (exact repeats), query_log (every request) and
daily_usage (questions sent to the models per day)."""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from typing import Any

from psycopg.types.json import Jsonb

# USD per million tokens (input, output), Bedrock on-demand. An estimate for the
# log, not a bill: cross-region profiles and batch pricing can differ.
LLM_PRICES = {
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-sonnet-4": (3.00, 15.00),
}
RERANK_PRICE = (
    0.002  # Cohere Rerank 3.5 on Bedrock: $2 per 1,000 queries (up to 100 docs)
)


def cache_key(question: str, filters: dict[str, Any]) -> str:
    """sha256 of the normalised question and its filters. Case, spacing and a trailing
    question mark don't change the key."""
    q = re.sub(r"\s+", " ", question).strip().lower().rstrip("?").strip()
    return hashlib.sha256(
        json.dumps({"q": q, "filters": filters}, sort_keys=True, default=list).encode()
    ).hexdigest()


def estimate_cost(
    profile: str, usage: dict[str, int | None], rerank_calls: int
) -> float | None:
    price = next((p for name, p in LLM_PRICES.items() if name in profile), None)
    if price is None:
        return None  # local or unknown model
    tokens_in, tokens_out = (
        usage.get("input_tokens") or 0,
        usage.get("output_tokens") or 0,
    )
    cost = (tokens_in * price[0] + tokens_out * price[1]) / 1_000_000
    if "cohere.rerank" in profile:
        cost += rerank_calls * RERANK_PRICE
    return round(cost, 6)


class Store:
    def __init__(self, pool: Any) -> None:
        self.pool = pool

    async def ping(self) -> None:
        async with self.pool.connection() as conn:
            await conn.execute("SELECT 1")

    async def cached(self, key: str, profile: str) -> dict[str, Any] | None:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "SELECT citations FROM answer_cache WHERE query_hash = %s AND profile = %s",
                (key, profile),
            )
            row = await cur.fetchone()
        return row[0] if row else None

    async def cache(self, key: str, profile: str, answer: dict[str, Any]) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                "INSERT INTO answer_cache (query_hash, profile, answer, citations) VALUES (%s, %s, %s, %s) "
                "ON CONFLICT (query_hash, profile) DO NOTHING",
                (key, profile, answer["text"], Jsonb(answer)),
            )

    async def claim_question(self, limit: int) -> bool:
        """Add one to today's count (UTC) and return True, or False if it is at the limit.
        One statement, so concurrent requests are counted one after the other."""
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """INSERT INTO daily_usage AS d (day, questions)
                   VALUES ((now() AT TIME ZONE 'utc')::date, 1)
                   ON CONFLICT (day) DO UPDATE SET questions = d.questions + 1
                                             WHERE d.questions < %s
                   RETURNING questions""",
                (limit,),
            )
            return await cur.fetchone() is not None

    async def log(
        self,
        request_id: uuid.UUID,
        profile: str,
        answer: dict[str, Any],
        cost: float | None,
    ) -> None:
        passages = answer.get("passages", [])
        usage = answer.get("usage") or {}
        async with self.pool.connection() as conn:
            await conn.execute(
                """INSERT INTO query_log (request_id, question, filters, profile, chunk_ids, scores,
                                          stage_ms, tokens_in, tokens_out, cost_usd, answer, refused)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                (
                    request_id,
                    answer["question"],
                    Jsonb(answer.get("filters") or {}),
                    profile,
                    [p["chunk_id"] for p in passages],
                    Jsonb(
                        {
                            "rerank": [p["score"] for p in passages],
                            "reason": answer.get("reason"),
                        }
                    ),
                    Jsonb(answer.get("timings_ms") or {}),
                    usage.get("input_tokens"),
                    usage.get("output_tokens"),
                    cost,
                    answer["text"],
                    answer["refused"],
                ),
            )

    async def feedback(
        self, request_id: uuid.UUID, rating: int, note: str | None
    ) -> bool:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "UPDATE query_log SET feedback = %s, feedback_note = %s, feedback_at = now() WHERE request_id = %s",
                (rating, note, request_id),
            )
            return cur.rowcount == 1
