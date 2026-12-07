"""Spans, request IDs and JSON logs, captured in memory."""

import asyncio
import json
import logging

import pytest
from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from test_api import FakeLLM, MemoryStore, Q, search

from rag_app import telemetry as T
from rag_app.api.main import create_app
from rag_app.generation.chain import RagPipeline
from rag_app.retrieval.rerank import RerankingRetriever
from rag_app.retrieval.vector import Filters, Hit


@pytest.fixture(scope="module")
def exporter():
    T.setup_tracing("none")
    exp = InMemorySpanExporter()
    trace.get_tracer_provider().add_span_processor(SimpleSpanProcessor(exp))
    return exp


@pytest.fixture
def spans(exporter):
    exporter.clear()
    return exporter


@pytest.fixture
def client():
    pipe = RagPipeline(search, FakeLLM())
    pipe.profile = "titan | cohere.rerank-v3-5:0 | " + FakeLLM.model
    with TestClient(
        create_app(pipe, MemoryStore(), api_keys=set(), rate_limit=1000)
    ) as c:
        yield c


def by_name(exp):
    return {s.name: s for s in exp.get_finished_spans()}


def is_under(span, ancestor, exp):
    """True if `ancestor` is on span's parent chain (FastAPI may add spans in between)."""
    parents = {s.context.span_id: s.parent for s in exp.get_finished_spans()}
    p = span.parent
    while p is not None:
        if p.span_id == ancestor.context.span_id:
            return True
        p = parents.get(p.span_id)
    return False


def test_ask_is_one_trace_with_a_span_per_stage(client, spans):
    r = client.post("/v1/ask", json={"question": Q})
    got = by_name(spans)
    assert {
        "HTTP POST /v1/ask",
        "cache.lookup",
        "rag.answer",
        "rag.retrieve",
        "gen_ai.chat",
        "query_log.write",
    } <= set(got)
    assert len({s.context.trace_id for s in got.values()}) == 1

    root = got["HTTP POST /v1/ask"]
    assert root.attributes["rag.request_id"] == r.headers["X-Request-ID"]
    assert root.attributes["http.response.status_code"] == 200
    assert is_under(got["rag.answer"], root, spans) and is_under(
        got["gen_ai.chat"], got["rag.answer"], spans
    )
    assert got["rag.answer"].attributes["rag.refused"] is False
    assert got["rag.retrieve"].attributes["rag.gate"] == "pass"
    assert got["rag.retrieve"].attributes["rag.filter.tickers"] == ("MSFT",)

    gen = got["gen_ai.chat"].attributes
    assert gen["gen_ai.request.model"] == FakeLLM.model
    assert (
        gen["gen_ai.usage.input_tokens"] == 1000
        and gen["gen_ai.usage.output_tokens"] == 50
    )
    assert gen["gen_ai.response.finish_reasons"] == ("end_turn",)
    assert got["cache.lookup"].attributes["rag.cache_hit"] is False


def test_stream_spans_and_time_to_first_token(client, spans):
    r = client.post("/v1/ask/stream", json={"question": Q})
    assert "event: done" in r.text
    got = by_name(spans)
    root, gen = got["HTTP POST /v1/ask/stream"], got["gen_ai.chat"]
    assert is_under(gen, root, spans)
    assert gen.attributes["rag.time_to_first_token_ms"] >= 0
    assert root.attributes["rag.refused"] is False and root.attributes["rag.cited"] == 1
    done = json.loads(r.text.split("event: done\ndata: ")[1].split("\n")[0])
    assert "first_token" in done["timings_ms"]


def test_failed_request_marks_root_span_as_error(spans):
    pipe = RagPipeline(search, FakeLLM(fail=True))
    with TestClient(
        create_app(pipe, MemoryStore(), api_keys=set(), rate_limit=1000)
    ) as c:
        assert c.post("/v1/ask", json={"question": Q}).status_code == 502
    root = by_name(spans)["HTTP POST /v1/ask"]
    assert root.status.status_code == trace.StatusCode.ERROR


def test_rerank_span(spans):
    class Scorer:
        model = "fake-rerank"

        async def score(self, question, texts):
            return [float(len(t)) for t in texts]

    async def base(question, k, filters):
        return [Hit(i, "META", 2025, "7", None, "x" * i, 0.0) for i in range(1, 6)]

    out = asyncio.run(
        RerankingRetriever(base, Scorer()).search("q", 2, Filters(tickers=("META",)))
    )
    assert out[0].hit.chunk_id == 5
    s = by_name(spans)["rerank"].attributes
    assert (
        s["rag.rerank_model"] == "fake-rerank"
        and s["rag.candidates"] == 5
        and s["rag.top_score"] == 5.0
    )


def test_json_logs_carry_request_and_trace_ids(capsys):
    T.setup_tracing("none")
    T.setup_logging(fmt="json")
    token = T.request_id_var.set("0b7c5c9e-1111-2222-3333-444455556666")
    try:
        with T.span("work"):
            logging.getLogger("rag_app.test").info(
                "answer", extra={"cost_usd": 0.0035, "refused": False}
            )
    finally:
        T.request_id_var.reset(token)
        T.setup_logging(fmt="text")
    line = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert line["message"] == "answer" and line["level"] == "INFO"
    assert line["request_id"].startswith("0b7c5c9e") and len(line["trace_id"]) == 32
    assert line["cost_usd"] == 0.0035 and line["refused"] is False


def test_clean_attrs_and_exporter_choice():
    assert T.clean_attrs(
        {"a": None, "b": (2024, 2025), "c": [None], "d": {"x": 1}, "e": [1, "a"]}
    ) == {
        "b": [2024, 2025],
        "d": "{'x': 1}",
        "e": ["1", "a"],
    }
    T._configured = False
    with pytest.raises(ValueError, match="none, console or otlp"):
        T.setup_tracing("jaeger")
    T._configured = True
