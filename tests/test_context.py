"""Tests for rag_app.ingest.context with a fake Bedrock client (offline)."""

import json

from rag_app.ingest import context as X
from rag_app.ingest.chunking import RawChunk


class FakeBedrock:
    def __init__(self):
        self.calls = []

    def converse(self, **kw):
        content = kw["messages"][0]["content"]
        self.calls.append(content)
        chunk = content[2]["text"].split("<chunk>\n")[1].split("\n</chunk>")[0]
        first = len(self.calls) == 1
        usage = {
            "inputTokens": 50,
            "outputTokens": 20,
            "cacheWriteInputTokens": 1000 if first else 0,
            "cacheReadInputTokens": 0 if first else 1000,
        }
        return {
            "output": {
                "message": {"content": [{"text": f"  Context for\n{chunk[:6]} "}]}
            },
            "usage": usage,
        }


def raw_chunks():
    return [RawChunk("7", None, f"body {i} text", 0) for i in range(3)]


def test_windows_split_at_paragraphs_and_cap_length():
    section = "\n\n".join("p" * 40 for _ in range(10))
    ws = X.windows(section, limit=100)
    assert all(len(w) <= 100 for w in ws) and "".join(ws).count("p") == 400
    assert X.windows("") == [""]


def test_assign_windows_by_relative_position():
    section = "\n\n".join(f"para{i}" * 10 for i in range(4))
    raw = [RawChunk("7", None, f"b{i}", 0) for i in range(4)]
    ws = X.assign_windows(raw, [section])
    assert len(set(ws)) >= 1 and ws[0] == X.windows(section)[0]


def test_contexts_use_a_cache_point_and_are_cached_on_disk(tmp_path):
    fake = FakeBedrock()
    cache = tmp_path / "ctx.jsonl"
    cx = X.Contextualizer(client=fake, cache_path=cache, concurrency=1)
    out = cx.run(
        "MSFT", 2025, raw_chunks(), ["body 0 text\n\nbody 1 text\n\nbody 2 text"]
    )
    assert out == ["Context for body 0", "Context for body 1", "Context for body 2"]
    assert all(c[1] == {"cachePoint": {"type": "default"}} for c in fake.calls)
    assert (
        cx.usage.calls == 3
        and cx.usage.cache_write == 1000
        and cx.usage.cache_read == 2000
    )
    assert len(cache.read_text().splitlines()) == 3 and json.loads(
        cache.read_text().splitlines()[0]
    )

    again = X.Contextualizer(client=FakeBedrock(), cache_path=cache)
    assert (
        again.run(
            "MSFT", 2025, raw_chunks(), ["body 0 text\n\nbody 1 text\n\nbody 2 text"]
        )
        == out
    )
    assert again.usage.calls == 0 and again.usage.cached == 3


def test_estimate_counts_one_cache_write_per_window():
    u = X.estimate(raw_chunks(), ["x" * 4000])
    assert u.calls == 3 and u.cache_write == 1000 and u.cache_read == 2000
