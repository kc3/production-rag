"""Tracing, request IDs and structured logs.

Every request gets a request ID (taken from a valid incoming X-Request-ID, or a
new UUID) and an OpenTelemetry trace with one span per stage:

    HTTP POST /v1/ask
    ├── cache.lookup
    ├── rag.retrieve                    filters, entities, top rerank score, gate result
    │   └── retrieve.hybrid  (× entity)
    │       ├── retrieve.dense  ── embed.query
    │       ├── retrieve.keyword
    │       └── rerank
    ├── gen_ai.chat                     model, tokens, finish reason, time to first token
    └── query_log.write

Exporter, from RAG_OTEL_EXPORTER:
    none     (default) spans are created, so logs carry trace IDs, but nothing is sent
    console  print spans to stdout, for local debugging
    otlp     OTLP over HTTP to OTEL_EXPORTER_OTLP_ENDPOINT: Langfuse, an ADOT
             collector for X-Ray, Jaeger... (Project 3 switches this on)

Logs: LOG_FORMAT=json gives one JSON object per line with request_id, trace_id
and span_id, for CloudWatch Logs Insights; the default is readable text.
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import time
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

SERVICE_NAME = "rag-app"
tracer = trace.get_tracer("rag_app")
request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "request_id", default=None
)
_configured = False


def setup_tracing(
    exporter: str | None = None, service_name: str = SERVICE_NAME
) -> None:
    """Install the SDK tracer provider once per process. Safe to call again."""
    global _configured
    if _configured:
        return
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import (
        BatchSpanProcessor,
        ConsoleSpanExporter,
        SimpleSpanProcessor,
    )

    exporter = (exporter or os.environ.get("RAG_OTEL_EXPORTER") or "none").lower()
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    if exporter == "console":
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    elif exporter == "otlp":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    elif exporter != "none":
        raise ValueError(
            f"RAG_OTEL_EXPORTER must be none, console or otlp, not {exporter!r}"
        )
    trace.set_tracer_provider(provider)
    _configured = True


def clean_attrs(attrs: Mapping[str, Any]) -> dict[str, Any]:
    """OTel attributes must be str, bool, int, float, or a list of one of those types."""
    out: dict[str, Any] = {}
    for key, value in attrs.items():
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            value = [v for v in value if v is not None]
            if not value:
                continue
            if len({type(v) for v in value}) > 1 or not isinstance(
                value[0], (str, bool, int, float)
            ):
                value = [str(v) for v in value]
        elif not isinstance(value, (str, bool, int, float)):
            value = str(value)
        out[key] = value
    return out


@contextmanager
def span(name: str, **attrs: Any) -> Iterator[Span]:
    """A child span of whatever is current. Dots in keyword names: pass a dict via **{"a.b": 1}."""
    with tracer.start_as_current_span(name, attributes=clean_attrs(attrs)) as s:
        yield s


def set_attrs(s: Span, **attrs: Any) -> None:
    s.set_attributes(clean_attrs(attrs))


def current_ids() -> dict[str, str | None]:
    ctx = trace.get_current_span().get_span_context()
    return {
        "request_id": request_id_var.get(),
        "trace_id": format(ctx.trace_id, "032x") if ctx.is_valid else None,
        "span_id": format(ctx.span_id, "016x") if ctx.is_valid else None,
    }


# --- Logs -------------------------------------------------------------------------------

_STD = set(vars(logging.LogRecord("", 0, "", 0, "", (), None))) | {
    "message",
    "asctime",
    "taskName",
}


class JsonFormatter(logging.Formatter):
    """One JSON object per line; `extra={...}` fields are included as top-level keys."""

    def format(self, record: logging.LogRecord) -> str:
        out: dict[str, Any] = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S")
            + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            **{k: v for k, v in current_ids().items() if v},
            **{k: v for k, v in vars(record).items() if k not in _STD},
        }
        if record.exc_info:
            out["exception"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str)


class TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        rid = request_id_var.get()
        base = super().format(record)
        return f"{base} [{rid[:8]}]" if rid else base


def setup_logging(level: str | None = None, fmt: str | None = None) -> None:
    fmt = (fmt or os.environ.get("LOG_FORMAT") or "text").lower()
    handler = logging.StreamHandler()
    handler.setFormatter(
        JsonFormatter()
        if fmt == "json"
        else TextFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level or os.environ.get("LOG_LEVEL", "INFO"))
    logging.Formatter.converter = time.gmtime


# --- Request middleware (pure ASGI, so streamed responses are timed to their last byte) ---


def _valid_request_id(value: str | None) -> str | None:
    try:
        return str(uuid.UUID(value)) if value else None
    except ValueError:
        return None


class RequestContextMiddleware:
    """Request ID, a root span per HTTP request, and one access-log line."""

    def __init__(self, app: Any) -> None:
        self.app = app
        self.log = logging.getLogger("rag_app.access")

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        rid = _valid_request_id(
            headers.get(b"x-request-id", b"").decode() or None
        ) or str(uuid.uuid4())
        token = request_id_var.set(rid)
        scope.setdefault("state", {})["request_id"] = rid
        method, path = scope["method"], scope["path"]
        status = {"code": 500}
        started = time.perf_counter()

        async def send_with_id(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
                message.setdefault("headers", []).append(
                    (b"x-request-id", rid.encode())
                )
            await send(message)

        with tracer.start_as_current_span(
            f"HTTP {method} {path}",
            kind=trace.SpanKind.SERVER,
            attributes={
                "http.request.method": method,
                "url.path": path,
                "rag.request_id": rid,
            },
        ) as root:
            try:
                await self.app(scope, receive, send_with_id)
            except Exception as exc:
                root.record_exception(exc)
                root.set_status(Status(StatusCode.ERROR))
                raise
            finally:
                root.set_attribute("http.response.status_code", status["code"])
                if status["code"] >= 500:
                    root.set_status(Status(StatusCode.ERROR))
                ms = round((time.perf_counter() - started) * 1000)
                if path not in ("/healthz", "/readyz"):
                    self.log.info(
                        "%s %s %s %dms",
                        method,
                        path,
                        status["code"],
                        ms,
                        extra={
                            "http_method": method,
                            "path": path,
                            "status": status["code"],
                            "duration_ms": ms,
                        },
                    )
                request_id_var.reset(token)
