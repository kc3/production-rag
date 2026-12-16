"""API tests with a fake retriever, a fake streaming model and an in-memory store."""

import json
import os
import uuid
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from rag_app.api.main import RateLimiter, create_app, seconds_to_midnight
from rag_app.api.store import cache_key, estimate_cost
from rag_app.generation.chain import RagPipeline
from rag_app.generation.prompts import NOT_FOUND
from rag_app.providers.llm import Completion
from rag_app.retrieval.rerank import RerankedHit
from rag_app.retrieval.vector import Hit

PASSAGE = "MSFT · FY2025 · Item 1\n\nwe employed approximately 228,000 people on a full-time basis"
REPLY = ["Microsoft employed ", "approximately 228,000 people ", "[1]."]


class FakeLLM:
    model = "global.anthropic.claude-haiku-4-5-20251001-v1:0"

    def __init__(self, parts=REPLY, fail=False):
        self.parts, self.fail, self.calls = parts, fail, 0

    async def complete(self, system, user, max_tokens=1024):
        self.calls += 1
        if self.fail:
            raise RuntimeError("bedrock down")
        return Completion("".join(self.parts), 1000, 50, "end_turn")

    async def stream(self, system, user, max_tokens=1024):
        self.calls += 1
        if self.fail:
            raise RuntimeError("bedrock down")
        for p in self.parts:
            yield p
        yield Completion("".join(self.parts).strip(), 1000, 50, "end_turn")


async def search(question, k, filters):
    if filters and filters.fiscal_years == (2027,):
        return []
    return [
        RerankedHit(Hit(11, "MSFT", 2025, "1", "Human capital", PASSAGE, 0.0), 0.95, 1)
    ]


class MemoryStore:
    def __init__(self):
        self.cache_rows, self.logs, self.feedbacks = {}, {}, {}
        self.questions = 0

    async def ping(self):
        pass

    async def cached(self, key, profile):
        return self.cache_rows.get((key, profile))

    async def cache(self, key, profile, answer):
        self.cache_rows[(key, profile)] = json.loads(json.dumps(answer, default=list))

    async def claim_question(self, limit):
        if self.questions >= limit:
            return False
        self.questions += 1
        return True

    async def log(self, request_id, profile, answer, cost):
        self.logs[request_id] = {"answer": answer, "cost": cost, "profile": profile}

    async def feedback(self, request_id, rating, note):
        if request_id not in self.logs:
            return False
        self.feedbacks[request_id] = (rating, note)
        return True


@pytest.fixture
def env():
    llm, store = FakeLLM(), MemoryStore()
    pipe = RagPipeline(search, llm)
    pipe.profile = "amazon.titan-embed-text-v2:0 | cohere.rerank-v3-5:0 | " + llm.model
    with TestClient(create_app(pipe, store, api_keys=set(), rate_limit=1000)) as client:
        yield client, llm, store


def events(resp):
    out = []
    for block in resp.text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


Q = "How many people did Microsoft employ in fiscal 2025?"


def test_healthz_and_readyz(env):
    client, _, store = env
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").json()["status"] == "ready"

    async def down():
        raise OSError("db gone")

    store.ping = down
    assert client.get("/healthz").status_code == 200  # liveness ignores dependencies
    assert client.get("/readyz").status_code == 503


def test_ask_answers_logs_and_caches(env):
    client, llm, store = env
    r = client.post("/v1/ask", json={"question": Q})
    body = r.json()
    assert r.status_code == 200 and body["cached"] is False
    assert body["text"] == "Microsoft employed approximately 228,000 people [1]."
    assert body["cited"] == [1] and body["passages"][0]["chunk_id"] == 11
    assert "contexts" not in body
    quote = "we employed approximately 228,000 people on a full-time basis"
    assert body["passages"][0]["excerpts"][0]["quote"] == quote
    rid = uuid.UUID(body["request_id"])
    assert r.headers["X-Request-ID"] == str(rid)
    assert store.logs[rid]["cost"] == pytest.approx((1000 * 1 + 50 * 5) / 1e6 + 0.002)

    again = client.post(
        "/v1/ask",
        json={"question": "  how many people did microsoft employ in FISCAL 2025 "},
    ).json()
    assert again["cached"] is True and again["text"] == body["text"]
    assert again["passages"] == body["passages"]
    assert llm.calls == 1 and len(store.logs) == 2
    assert store.logs[uuid.UUID(again["request_id"])]["cost"] == 0.0


def test_stream_event_order_and_content(env):
    client, _, store = env
    r = client.post("/v1/ask/stream", json={"question": Q})
    assert r.headers["content-type"].startswith("text/event-stream")
    ev = events(r)
    assert [e for e, _ in ev] == ["meta", "sources", "delta", "delta", "delta", "done"]
    assert ev[0][1]["cached"] is False
    assert ev[1][1]["passages"][0]["ticker"] == "MSFT"
    assert "".join(d["text"] for e, d in ev if e == "delta") == "".join(REPLY)
    done = ev[-1][1]
    assert done["refused"] is False and done["cited"] == [1] and "contexts" not in done
    assert uuid.UUID(ev[0][1]["request_id"]) in store.logs

    cached = events(client.post("/v1/ask/stream", json={"question": Q}))
    assert [e for e, _ in cached] == ["meta", "sources", "delta", "done"] and cached[0][
        1
    ]["cached"] is True


def test_stream_gate_refusal_skips_model(env):
    client, llm, store = env
    ev = events(
        client.post(
            "/v1/ask/stream",
            json={"question": "What dividend will Microsoft pay in fiscal year 2027?"},
        )
    )
    assert [e for e, _ in ev] == ["meta", "sources", "done"]
    assert ev[-1][1]["text"] == NOT_FOUND and ev[-1][1]["reason"] == "no_passages"
    assert llm.calls == 0 and store.cache_rows == {}  # gate refusals are not cached


def test_uncited_stream_ends_as_refusal(env):
    client, llm, _ = env
    llm.parts = ["Microsoft is big."]
    ev = events(client.post("/v1/ask/stream", json={"question": Q}))
    assert ev[-2] == ("delta", {"text": "Microsoft is big."})
    assert ev[-1][1]["text"] == NOT_FOUND and ev[-1][1]["reason"] == "uncited"


def test_upstream_failure(env):
    client, llm, store = env
    llm.fail = True
    r = client.post("/v1/ask", json={"question": Q})
    assert r.status_code == 502 and "RuntimeError" in r.json()["detail"]
    ev = events(client.post("/v1/ask/stream", json={"question": Q}))
    assert [e for e, _ in ev] == ["meta", "sources", "error"]
    assert store.logs == {}


def test_feedback(env):
    client, _, store = env
    rid = client.post("/v1/ask", json={"question": Q}).json()["request_id"]
    assert (
        client.post(
            "/v1/feedback", json={"request_id": rid, "rating": -1, "note": "wrong year"}
        ).status_code
        == 204
    )
    assert store.feedbacks[uuid.UUID(rid)] == (-1, "wrong year")
    assert (
        client.post(
            "/v1/feedback", json={"request_id": str(uuid.uuid4()), "rating": 1}
        ).status_code
        == 404
    )
    assert (
        client.post("/v1/feedback", json={"request_id": rid, "rating": 5}).status_code
        == 422
    )


def test_question_validation(env):
    client, _, _ = env
    assert client.post("/v1/ask", json={"question": "hi"}).status_code == 422
    assert client.post("/v1/ask", json={"question": "x" * 1001}).status_code == 422


def test_request_id_is_kept_or_created(env):
    client, _, store = env
    rid = str(uuid.uuid4())
    r = client.post("/v1/ask", json={"question": Q}, headers={"X-Request-ID": rid})
    assert r.headers["X-Request-ID"] == rid == r.json()["request_id"]
    assert uuid.UUID(rid) in store.logs
    r = client.post(
        "/v1/ask", json={"question": Q}, headers={"X-Request-ID": "not-a-uuid"}
    )
    assert r.headers["X-Request-ID"] != "not-a-uuid" and uuid.UUID(
        r.headers["X-Request-ID"]
    )
    assert client.get("/healthz").headers["X-Request-ID"]


def test_api_key_and_rate_limit():
    pipe = RagPipeline(search, FakeLLM())
    app = create_app(pipe, MemoryStore(), api_keys={"k1", "k2"}, rate_limit=2)
    with TestClient(app) as client:
        assert client.post("/v1/ask", json={"question": Q}).status_code == 401
        assert (
            client.post(
                "/v1/ask", json={"question": Q}, headers={"X-API-Key": "nope"}
            ).status_code
            == 401
        )
        ok = {"X-API-Key": "k2"}
        assert (
            client.post("/v1/ask", json={"question": Q}, headers=ok).status_code == 200
        )
        assert (
            client.post("/v1/ask/stream", json={"question": Q}, headers=ok).status_code
            == 200
        )
        r = client.post("/v1/ask", json={"question": Q}, headers=ok)
        assert r.status_code == 429 and 0 < int(r.headers["Retry-After"]) <= 60
        assert (
            client.post(
                "/v1/ask", json={"question": Q}, headers={"X-API-Key": "k1"}
            ).status_code
            == 200
        )
        assert client.get("/readyz").status_code == 200  # health checks need no key


def test_rate_limiter_window_resets():
    rl = RateLimiter(1)
    assert rl.check("k", now=120.0) is None
    assert rl.check("k", now=150.0) == 30
    assert rl.check("k", now=180.0) is None


def test_rate_limiter_forgets_old_visitors():
    rl = RateLimiter(1)
    for i in range(100):
        rl.check(f"visitor-{i}", now=120.0)
    rl.check("k", now=180.0)
    assert rl.counts == {"k": 1}


def open_client(store, **kwargs):
    return TestClient(
        create_app(RagPipeline(search, FakeLLM()), store, api_keys=set(), **kwargs)
    )


def ask(client, question=Q, path="/v1/ask", **headers):
    return client.post(path, json={"question": question}, headers=headers)


def test_open_api_limits_each_visitor_by_proxy_header():
    with open_client(
        MemoryStore(), rate_limit=1, client_ip_header="CloudFront-Viewer-Address"
    ) as client:

        def status(address):
            return ask(client, **{"CloudFront-Viewer-Address": address}).status_code

        assert status("198.51.100.10:46532") == 200
        assert status("198.51.100.10:50000") == 429  # same visitor, another port
        assert status("198.51.100.11:46532") == 200
        assert status("2001:db8:1:2::a:46532") == 200
        assert status("[2001:db8:1:2::b]:46532") == 429  # same /64
        assert status("2001:db8:1:3::a:46532") == 200
        assert status("garbage") == 200  # falls back to the connection's address
        assert status("more garbage") == 429


def test_open_api_ignores_unchecked_keys_and_untrusted_headers():
    with open_client(MemoryStore(), rate_limit=1) as client:
        assert ask(client, **{"X-API-Key": "a"}).status_code == 200
        assert ask(client, **{"X-API-Key": "b"}).status_code == 429
        spoofed = {"CloudFront-Viewer-Address": "198.51.100.10:1"}
        assert ask(client, **spoofed).status_code == 429


@pytest.mark.parametrize("path", ["/v1/ask", "/v1/ask/stream"])
def test_daily_limit_covers_everyone_but_not_cached_answers(path):
    store = MemoryStore()
    with open_client(store, rate_limit=1000, daily_limit=2) as client:
        assert ask(client, "How many people did Microsoft employ?").status_code == 200
        assert ask(client, "How many staff did Microsoft have?").status_code == 200
        r = ask(client, "What was the Microsoft headcount?", path)
        assert r.status_code == 429 and "daily question limit" in r.json()["detail"]
        assert 0 < int(r.headers["Retry-After"]) <= 86_400
        # An answer from the cache costs nothing, so it still works at the limit.
        assert ask(client, "How many people did Microsoft employ?", path).is_success
        assert store.questions == 2


@pytest.mark.parametrize("path", ["/v1/ask", "/v1/ask/stream"])
def test_daily_limit_fails_closed(path):
    store = MemoryStore()

    async def down(limit):
        raise OSError("db gone")

    store.claim_question = down
    with open_client(store, rate_limit=1000, daily_limit=2) as client:
        assert ask(client, path=path).status_code == 503


def test_seconds_to_midnight():
    assert seconds_to_midnight(datetime(2026, 12, 31, 23, 59, 30, tzinfo=UTC)) == 30
    assert seconds_to_midnight(datetime(2026, 12, 31, tzinfo=UTC)) == 86_400


def test_cache_key_and_cost():
    f = {"tickers": ("MSFT",), "fiscal_years": None}
    assert cache_key("Azure growth?", f) == cache_key("  azure   GROWTH ", f)
    assert cache_key("Azure growth?", f) != cache_key(
        "Azure growth?", {"tickers": ("AMZN",), "fiscal_years": None}
    )
    assert (
        estimate_cost("bge-m3 | no-rerank | qwen2.5:7b", {"input_tokens": 9}, 1) is None
    )


# --- Postgres store (needs TEST_DATABASE_URL, migrated; clears query_log and answer_cache) ---

URL = os.environ.get("TEST_DATABASE_URL")


@pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")
def test_store_round_trip():
    import asyncio

    from psycopg_pool import AsyncConnectionPool

    from rag_app.api.store import Store

    answer = {
        "question": Q,
        "text": "About 228,000 [1].",
        "refused": False,
        "reason": None,
        "passages": [{"n": 1, "chunk_id": 11, "score": 0.95}],
        "cited": [1],
        "filters": {"tickers": ["MSFT"], "fiscal_years": [2025]},
        "timings_ms": {"retrieve": 400, "generate": 900},
        "usage": {"input_tokens": 1000, "output_tokens": 50},
    }

    async def run():
        async with AsyncConnectionPool(URL, min_size=1, max_size=2) as pool:
            async with pool.connection() as conn:
                await conn.execute("TRUNCATE query_log, answer_cache")
            store = Store(pool)
            await store.ping()
            rid = uuid.uuid4()
            await store.log(rid, "p", answer, 0.00125)
            await store.cache("k" * 64, "p", answer)
            await store.cache("k" * 64, "p", {**answer, "text": "second write ignored"})
            assert await store.cached("k" * 64, "p") == answer
            assert await store.cached("k" * 64, "other-profile") is None
            assert await store.feedback(rid, 1, "good") is True
            assert await store.feedback(uuid.uuid4(), 1, None) is False
            async with pool.connection() as conn:
                cur = await conn.execute(
                    "SELECT chunk_ids, stage_ms, tokens_in, cost_usd, refused, feedback FROM query_log"
                )
                return await cur.fetchone()

    chunk_ids, stage_ms, tokens_in, cost, refused, fb = asyncio.run(run())
    assert chunk_ids == [11] and stage_ms == answer["timings_ms"] and tokens_in == 1000
    assert float(cost) == 0.00125 and refused is False and fb == 1


@pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")
def test_daily_limit_holds_under_concurrency():
    import asyncio

    from psycopg_pool import AsyncConnectionPool

    from rag_app.api.store import Store

    async def run():
        async with AsyncConnectionPool(URL, min_size=1, max_size=8) as pool:
            async with pool.connection() as conn:
                await conn.execute("TRUNCATE daily_usage")
            store = Store(pool)
            return await asyncio.gather(*(store.claim_question(10) for _ in range(50)))

    assert sum(asyncio.run(run())) == 10
