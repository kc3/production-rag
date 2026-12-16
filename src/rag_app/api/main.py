"""HTTP API: cited answers over SEC 10-K filings.

    uvicorn rag_app.api.main:app --reload            # or: docker compose --profile api up

    POST /v1/ask          {"question": "..."}  → the full answer as JSON
    POST /v1/ask/stream   {"question": "..."}  → Server-Sent Events, text as it is generated
    POST /v1/feedback     {"request_id": "...", "rating": 1 | -1, "note": "..."}
    GET  /healthz         liveness: the process is up (no dependencies checked)
    GET  /readyz          readiness: the database answers; used by the ALB and the deploy smoke test

Auth: when RAG_API_KEYS (comma-separated) is set, /v1 routes need an X-API-Key
header with one of them; unset means open, for local work and the public demo.

Limits, each answered with 429 and Retry-After:
    RAG_RATE_LIMIT        requests per minute (default 30) per API key, or per visitor
                          when open. Counted in this process, which is enough for one task.
    RAG_DAILY_LIMIT       questions per UTC day for everyone together (default: no limit).
                          Counted in Postgres. Answers from the cache are free and not counted.
    RAG_CLIENT_IP_HEADER  header with the visitor's "address:port", for a server behind a
                          proxy. Set it only if the proxy overwrites what clients send.

RAG_SITE_DIR=site also serves the demo page at /, to work on it locally.

Every response carries X-Request-ID (a valid incoming one is kept). The same ID
keys the query_log row, tags the trace and appears on every log line.

Stream events, in order:
    meta     {"request_id", "profile", "cached"}
    sources  {"filters", "passages"}        once retrieval and reranking are done
    delta    {"text"}                       repeated, as the model writes
    done     the full answer                authoritative: an answer that fails the
                                            citation check ends here as a refusal
    error    {"message", "request_id"}      instead of done, if something upstream failed
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag_app.api.store import Store, cache_key, estimate_cost
from rag_app.generation.excerpts import add_excerpts
from rag_app.retrieval.filters import extract_filters, split_entities
from rag_app.retrieval.vector import Filters
from rag_app.telemetry import (
    RequestContextMiddleware,
    set_attrs,
    setup_logging,
    setup_tracing,
    span,
)

log = logging.getLogger("rag_app.api")
CACHEABLE = {
    None,
    "model",
}  # answers and model refusals; gate refusals are cheap to recompute


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class FeedbackRequest(BaseModel):
    request_id: uuid.UUID
    rating: Literal[-1, 1]
    note: str | None = Field(default=None, max_length=2000)


def public(answer: dict[str, Any]) -> dict[str, Any]:
    """The answer as clients see it. Passage texts stay server-side, except for the
    sentence or table row that backs each citation."""
    out = {k: v for k, v in answer.items() if k != "contexts"}
    if not answer["refused"]:
        out["passages"] = add_excerpts(
            answer["passages"], answer.get("contexts") or [], answer["text"]
        )
    return out


def _rerank_calls(filters: dict[str, Any]) -> int:
    tickers, years = filters.get("tickers"), filters.get("fiscal_years")
    f = Filters(
        tickers=tuple(tickers) if tickers else None,
        fiscal_years=tuple(years) if years else None,
    )
    return max(1, len(split_entities(f)))


def visitor(request: Request, header: str | None) -> str:
    """Who to count a request against when there are no API keys: the client address.

    IPv6 clients are counted per /64, the block a single connection usually gets, so
    that switching addresses within it does not reset the limit.
    """
    host = request.client.host if request.client else "anon"
    value = request.headers.get(header, "") if header else ""
    try:
        ip = ipaddress.ip_address(
            value.rpartition(":")[0].strip("[]") if value else host
        )
    except ValueError:
        return host
    if ip.version == 6:
        return str(ipaddress.ip_network((ip, 64), strict=False))
    return str(ip)


def seconds_to_midnight(now: datetime | None = None) -> int:
    """Until the daily limit resets, at 00:00 UTC."""
    now = now or datetime.now(UTC)
    midnight = (now + timedelta(days=1)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    return max(1, int((midnight - now).total_seconds()))


class RateLimiter:
    """Fixed one-minute window per key. In-process: fine for one task, not for many."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self.window = -1
        self.counts: dict[str, int] = {}

    def check(self, key: str, now: float | None = None) -> int | None:
        """None if allowed; otherwise seconds until the window resets."""
        now = time.time() if now is None else now
        window = int(now // 60)
        if window != self.window:  # also forgets every visitor of the last minute
            self.window, self.counts = window, {}
        count = self.counts.get(key, 0)
        if count >= self.per_minute:
            return 60 - int(now % 60)
        self.counts[key] = count + 1
        return None


def create_app(
    pipeline: Any = None,
    store: Any = None,
    api_keys: set[str] | None = None,
    rate_limit: int | None = None,
    daily_limit: int | None = None,
    client_ip_header: str | None = None,
) -> FastAPI:
    """Builds the production stack on startup unless a pipeline and store are passed (tests)."""
    setup_logging()
    setup_tracing()
    if api_keys is None:
        api_keys = {
            k.strip()
            for k in os.environ.get("RAG_API_KEYS", "").split(",")
            if k.strip()
        }
    limiter = RateLimiter(rate_limit or int(os.environ.get("RAG_RATE_LIMIT", "30")))
    per_day = daily_limit or int(os.environ.get("RAG_DAILY_LIMIT") or 0)
    ip_header = client_ip_header or os.environ.get("RAG_CLIENT_IP_HEADER")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        pool = None
        if pipeline is None:
            from rag_app.generation.chain import build_pipeline
            from rag_app.retrieval.hybrid import open_pool

            pool = await open_pool(
                max_size=int(os.environ.get("RAG_DB_POOL_SIZE", "10"))
            )
            app.state.pipeline, app.state.store = (
                await build_pipeline(pool),
                Store(pool),
            )
        else:
            app.state.pipeline, app.state.store = pipeline, store
        log.info(
            "ready",
            extra={"profile": app.state.pipeline.profile, "auth": bool(api_keys)},
        )
        if not api_keys:
            log.warning(
                "RAG_API_KEYS is not set: /v1 routes are open",
                extra={"daily_limit": per_day or None},
            )
        yield
        if pool is not None:
            await pool.close()

    app = FastAPI(title="10-K Analyst", version="0.3.0", lifespan=lifespan)
    app.add_middleware(RequestContextMiddleware)

    def authorise(request: Request) -> None:
        key = request.headers.get("x-api-key", "")
        if api_keys and not any(hmac.compare_digest(key, k) for k in api_keys):
            raise HTTPException(401, "missing or invalid X-API-Key")
        # An unchecked key must not count: a new one per request would avoid the limit.
        wait = limiter.check(key if api_keys else visitor(request, ip_header))
        if wait is not None:
            raise HTTPException(
                429, "rate limit exceeded", headers={"Retry-After": str(wait)}
            )

    v1 = APIRouter(prefix="/v1", dependencies=[Depends(authorise)])

    def request_id(request: Request) -> uuid.UUID:
        return uuid.UUID(request.scope["state"]["request_id"])

    async def lookup(request: Request, key: str) -> dict[str, Any] | None:
        with span("cache.lookup") as s:
            try:
                hit = await request.app.state.store.cached(
                    key, request.app.state.pipeline.profile
                )
            except Exception:  # a cache outage must not fail the request
                log.exception("cache lookup failed")
                hit = None
            set_attrs(s, **{"rag.cache_hit": hit is not None})
            return hit

    async def claim(request: Request) -> None:
        """Count a question that will reach the models, or refuse it. Counted before the
        work, so parallel requests cannot overshoot. If the count fails, so does the
        request: an unavailable database must not lift the limit."""
        if not per_day:
            return
        try:
            allowed = await request.app.state.store.claim_question(per_day)
        except Exception as exc:
            log.exception("daily limit check failed")
            raise HTTPException(503, "database unavailable") from exc
        if not allowed:
            log.warning("daily limit reached", extra={"daily_limit": per_day})
            raise HTTPException(
                429,
                "daily question limit reached; resets at 00:00 UTC",
                headers={"Retry-After": str(seconds_to_midnight())},
            )

    async def record(
        request: Request, rid: uuid.UUID, answer: dict[str, Any], key: str, cached: bool
    ) -> None:
        """Log the request and cache the answer. Failures are logged, never raised."""
        state = request.app.state
        profile = state.pipeline.profile
        usage = answer.get("usage") or {}
        cost = (
            0.0
            if cached
            else estimate_cost(profile, usage, _rerank_calls(answer["filters"]))
        )
        log.info(
            "answer",
            extra={
                "cached": cached,
                "refused": answer["refused"],
                "reason": answer.get("reason"),
                "timings_ms": answer.get("timings_ms"),
                "tokens_in": usage.get("input_tokens"),
                "tokens_out": usage.get("output_tokens"),
                "cost_usd": cost,
            },
        )
        with span("query_log.write"):
            try:
                await state.store.log(rid, profile, answer, cost)
                if not cached and answer.get("reason") in CACHEABLE:
                    await state.store.cache(key, profile, answer)
            except Exception:
                log.exception("query log / cache write failed")

    def key_for(question: str) -> str:
        f = extract_filters(question)
        return cache_key(
            question, {"tickers": f.tickers, "fiscal_years": f.fiscal_years}
        )

    def from_cache(
        hit: dict[str, Any], question: str, started: float
    ) -> dict[str, Any]:
        return {
            **hit,
            "question": question,
            "usage": {},
            "timings_ms": {"cache": round((time.perf_counter() - started) * 1000)},
        }

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(request: Request) -> dict[str, str]:
        try:
            await request.app.state.store.ping()
        except Exception as exc:
            raise HTTPException(503, "database unavailable") from exc
        return {"status": "ready", "profile": request.app.state.pipeline.profile}

    @v1.post("/ask")
    async def ask(body: AskRequest, request: Request) -> dict[str, Any]:
        rid = request_id(request)
        key = key_for(body.question)
        t0 = time.perf_counter()
        hit = await lookup(request, key)
        if hit is not None:
            answer = from_cache(hit, body.question, t0)
            await record(request, rid, answer, key, cached=True)
            return {"request_id": str(rid), "cached": True, **public(answer)}
        await claim(request)
        try:
            answer = (await request.app.state.pipeline.answer(body.question)).to_dict()
        except Exception as exc:  # Bedrock, database, ...
            log.exception("answer failed")
            raise HTTPException(
                502, f"upstream error ({type(exc).__name__}); request_id {rid}"
            ) from exc
        await record(request, rid, answer, key, cached=False)
        return {"request_id": str(rid), "cached": False, **public(answer)}

    @v1.post("/ask/stream")
    async def ask_stream(body: AskRequest, request: Request) -> StreamingResponse:
        rid = request_id(request)
        key = key_for(body.question)
        state = request.app.state
        # Before the stream starts, while a refusal can still be a plain 429.
        t0 = time.perf_counter()
        hit = await lookup(request, key)
        if hit is None:
            await claim(request)

        def sse(event: str, data: Any) -> str:
            return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"

        async def events() -> AsyncIterator[str]:
            yield sse(
                "meta",
                {
                    "request_id": str(rid),
                    "profile": state.pipeline.profile,
                    "cached": hit is not None,
                },
            )
            if hit is not None:
                answer = from_cache(hit, body.question, t0)
                yield sse(
                    "sources",
                    {"filters": answer["filters"], "passages": answer["passages"]},
                )
                yield sse("delta", {"text": answer["text"]})
                yield sse("done", public(answer))
                await record(request, rid, answer, key, cached=True)
                return
            try:
                async for event, payload in state.pipeline.stream(body.question):
                    if event == "sources":
                        yield sse(
                            "sources",
                            {
                                "filters": payload.filters,
                                "passages": payload.to_dict()["passages"],
                            },
                        )
                    elif event == "delta":
                        yield sse("delta", {"text": payload})
                    else:
                        answer = payload.to_dict()
                        yield sse("done", public(answer))
            except Exception as exc:
                log.exception("stream failed")
                yield sse(
                    "error",
                    {
                        "message": f"upstream error ({type(exc).__name__})",
                        "request_id": str(rid),
                    },
                )
                return
            await record(request, rid, answer, key, cached=False)

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @v1.post("/feedback", status_code=204)
    async def feedback(body: FeedbackRequest, request: Request) -> Response:
        if not await request.app.state.store.feedback(
            body.request_id, body.rating, body.note
        ):
            return JSONResponse({"detail": "unknown request_id"}, status_code=404)
        return Response(status_code=204)

    app.include_router(v1)

    # Last, so every API route wins. In production CloudFront serves the page from S3.
    if site := os.environ.get("RAG_SITE_DIR"):
        app.mount("/", StaticFiles(directory=site, html=True), name="site")
    return app


app = create_app()
