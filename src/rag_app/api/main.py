"""HTTP API: cited answers over SEC 10-K filings.

    uvicorn rag_app.api.main:app --reload            # or: docker compose --profile api up

    POST /ask          {"question": "..."}  → the full answer as JSON
    POST /ask/stream   {"question": "..."}  → Server-Sent Events, text as it is generated
    POST /feedback     {"request_id": "...", "rating": 1 | -1, "note": "..."}
    GET  /healthz

Stream events, in order:
    meta     {"request_id", "profile", "cached"}
    sources  {"filters", "passages"}        once retrieval and reranking are done
    delta    {"text"}                       repeated, as the model writes
    done     the full answer                authoritative: an answer that fails the
                                            citation check ends here as a refusal
    error    {"message", "request_id"}      instead of done, if something upstream failed

Every request is logged to query_log (latency per stage, tokens, cost estimate,
chunk ids). Exact repeats are served from answer_cache, keyed by the normalised
question and the model profile; ingest clears the cache when the corpus changes.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from rag_app.api.store import Store, cache_key, estimate_cost
from rag_app.retrieval.filters import split_entities
from rag_app.retrieval.vector import Filters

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
    """The answer as clients see it: passage texts stay server-side."""
    return {k: v for k, v in answer.items() if k != "contexts"}


def _rerank_calls(filters: dict[str, Any]) -> int:
    tickers, years = filters.get("tickers"), filters.get("fiscal_years")
    f = Filters(
        tickers=tuple(tickers) if tickers else None,
        fiscal_years=tuple(years) if years else None,
    )
    return max(1, len(split_entities(f)))


def create_app(pipeline: Any = None, store: Any = None) -> FastAPI:
    """Builds the production stack on startup unless a pipeline and store are passed (tests)."""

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
        log.info("profile: %s", app.state.pipeline.profile)
        yield
        if pool is not None:
            await pool.close()

    app = FastAPI(title="10-K Analyst", version="0.3.0", lifespan=lifespan)

    async def lookup(request: Request, key: str) -> dict[str, Any] | None:
        try:
            return await request.app.state.store.cached(
                key, request.app.state.pipeline.profile
            )
        except Exception:  # a cache outage must not fail the request
            log.exception("cache lookup failed")
            return None

    async def record(
        request: Request, rid: uuid.UUID, answer: dict[str, Any], key: str, cached: bool
    ) -> None:
        """Log the request and cache the answer. Failures are logged, never raised."""
        state = request.app.state
        profile = state.pipeline.profile
        try:
            cost = (
                0.0
                if cached
                else estimate_cost(
                    profile, answer.get("usage") or {}, _rerank_calls(answer["filters"])
                )
            )
            await state.store.log(rid, profile, answer, cost)
            if not cached and answer.get("reason") in CACHEABLE:
                await state.store.cache(key, profile, answer)
        except Exception:
            log.exception("query log / cache write failed for %s", rid)

    def key_for(question: str) -> str:
        from rag_app.retrieval.filters import extract_filters

        f = extract_filters(question)
        return cache_key(
            question, {"tickers": f.tickers, "fiscal_years": f.fiscal_years}
        )

    @app.get("/healthz")
    async def healthz(request: Request) -> dict[str, str]:
        try:
            await request.app.state.store.ping()
        except Exception as exc:
            raise HTTPException(503, "database unavailable") from exc
        return {"status": "ok", "profile": request.app.state.pipeline.profile}

    @app.post("/ask")
    async def ask(
        body: AskRequest, request: Request, response: Response
    ) -> dict[str, Any]:
        rid = uuid.uuid4()
        response.headers["X-Request-ID"] = str(rid)
        key = key_for(body.question)
        t0 = time.perf_counter()
        hit = await lookup(request, key)
        if hit is not None:
            answer = {
                **hit,
                "question": body.question,
                "usage": {},
                "timings_ms": {"cache": round((time.perf_counter() - t0) * 1000)},
            }
            await record(request, rid, answer, key, cached=True)
            return {"request_id": str(rid), "cached": True, **public(answer)}
        try:
            answer = (await request.app.state.pipeline.answer(body.question)).to_dict()
        except Exception as exc:  # Bedrock, database, ...
            log.exception("answer failed for %s", rid)
            raise HTTPException(
                502, f"upstream error ({type(exc).__name__}); request_id {rid}"
            ) from exc
        await record(request, rid, answer, key, cached=False)
        return {"request_id": str(rid), "cached": False, **public(answer)}

    @app.post("/ask/stream")
    async def ask_stream(body: AskRequest, request: Request) -> StreamingResponse:
        rid = uuid.uuid4()
        key = key_for(body.question)
        state = request.app.state

        def sse(event: str, data: Any) -> str:
            return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"

        async def events() -> AsyncIterator[str]:
            t0 = time.perf_counter()
            hit = await lookup(request, key)
            yield sse(
                "meta",
                {
                    "request_id": str(rid),
                    "profile": state.pipeline.profile,
                    "cached": hit is not None,
                },
            )
            if hit is not None:
                answer = {
                    **hit,
                    "question": body.question,
                    "usage": {},
                    "timings_ms": {"cache": round((time.perf_counter() - t0) * 1000)},
                }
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
                log.exception("stream failed for %s", rid)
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
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Request-ID": str(rid),
            },
        )

    @app.post("/feedback", status_code=204)
    async def feedback(body: FeedbackRequest, request: Request) -> Response:
        if not await request.app.state.store.feedback(
            body.request_id, body.rating, body.note
        ):
            return JSONResponse({"detail": "unknown request_id"}, status_code=404)
        return Response(status_code=204)

    return app


logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
app = create_app()
