"""Contextual retrieval: one or two LLM-written sentences that place each chunk in its filing.

A chunk such as "Revenue increased $13.6 billion or 7%" does not say whose revenue
or which year. Following Anthropic's contextual retrieval (2024), Claude Haiku reads
the chunk's Item section and writes a short context ("Microsoft's FY2023 MD&A, total
company results: ..."), which is placed after the header line before the chunk is
embedded and indexed for keyword search. Run it through the chunker:

    python -m rag_app.ingest.chunking --context            # chunker section-800-ctx
    python -m rag_app.ingest.chunking --context --dry-run   # chunk counts and cost estimate
    python -m rag_app.ingest.embed --chunker section-800-ctx

Cost control:
- The model sees a window of the section (at most WINDOW_CHARS, ~16k tokens), not
  the whole filing: JPM's MD&A alone is ~100k tokens. Windows split the section at
  paragraph breaks; each chunk gets the window at its relative position.
- The window is a prompt-cache prefix, so every chunk after the first in a window
  pays the cache-read price for it (Bedrock prompt caching, 5-minute TTL).
- Generated contexts are kept in data/context-cache/<model>.jsonl, keyed by model,
  prompt version, window and chunk. Reruns and interrupted runs only pay for what
  is missing.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag_app.ingest.chunking import RawChunk

MODEL = os.environ.get(
    "RAG_CONTEXT_MODEL", "global.anthropic.claude-haiku-4-5-20251001-v1:0"
)
PROMPT_VERSION = "v1"  # bump to regenerate every context after changing the prompt
WINDOW_CHARS = 64_000  # ~16k tokens
MAX_TOKENS = 150
CACHE_DIR = Path(__file__).resolve().parents[3] / "data" / "context-cache"
# USD per million tokens, Claude Haiku 4.5 on Bedrock: input, cache write, cache read, output.
PRICES = (1.00, 1.25, 0.10, 5.00)

SYSTEM = (
    "You write short retrieval context for chunks of SEC 10-K filings. The context "
    "is prepended to the chunk before it is indexed for search."
)
DOCUMENT = (
    "<document company={ticker!r} fiscal_year={year} item={item!r}>\n"
    "{window}\n</document>"
)
INSTRUCTION = """Here is a chunk from that document:
<chunk>
{chunk}
</chunk>
In one or two sentences (at most 60 words), situate this chunk within the document to
improve search retrieval: name the company, the fiscal year and the section, and say
what the chunk's figures or statements refer to (which segment, product, metric or
period). Do not repeat the chunk's numbers. Answer with the context only."""


def windows(section: str, limit: int = WINDOW_CHARS) -> list[str]:
    """Split a section at paragraph breaks into windows of at most `limit` characters."""
    out: list[str] = []
    cur: list[str] = []
    size = 0
    for para in section.split("\n\n"):
        if cur and size + len(para) + 2 > limit:
            out.append("\n\n".join(cur))
            cur, size = [], 0
        cur.append(para[:limit])
        size += len(para) + 2
    if cur:
        out.append("\n\n".join(cur))
    return out or [""]


def assign_windows(raw: Sequence[RawChunk], sections: Sequence[str]) -> list[str]:
    """For each chunk, the window of its section at the chunk's relative position."""
    per_section = {s: windows(text) for s, text in enumerate(sections)}
    counts: dict[int, int] = {}
    for r in raw:
        counts[r.section] = counts.get(r.section, 0) + 1
    seen: dict[int, int] = {}
    out = []
    for r in raw:
        i = seen.get(r.section, 0)
        seen[r.section] = i + 1
        ws = per_section[r.section]
        out.append(ws[min(len(ws) - 1, i * len(ws) // counts[r.section])])
    return out


def _key(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


@dataclass
class Usage:
    calls: int = 0
    cached: int = 0  # contexts reused from the cache file
    input: int = 0
    cache_write: int = 0
    cache_read: int = 0
    output: int = 0

    def cost(self) -> float:
        p = PRICES
        return (
            self.input * p[0]
            + self.cache_write * p[1]
            + self.cache_read * p[2]
            + self.output * p[3]
        ) / 1e6


@dataclass
class Contextualizer:
    model: str = MODEL
    concurrency: int = int(os.environ.get("RAG_CONTEXT_WORKERS", "2"))
    client: Any = None
    cache_path: Path | None = None
    usage: Usage = field(default_factory=Usage)

    def __post_init__(self) -> None:
        if self.client is None:
            import boto3
            from botocore.config import Config

            self.client = boto3.client(
                "bedrock-runtime",
                config=Config(retries={"max_attempts": 10, "mode": "adaptive"}),
            )
        self.cache_path = self.cache_path or CACHE_DIR / (
            self.model.replace(":", "_").replace("/", "_") + ".jsonl"
        )
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, str] = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._cache[row["key"]] = row["context"]
        self._lock = threading.Lock()

    def _call(self, ticker: str, year: int, item: str, window: str, chunk: str) -> str:
        doc = DOCUMENT.format(ticker=ticker, year=year, item=item, window=window)
        resp = self.client.converse(
            modelId=self.model,
            system=[{"text": SYSTEM}],
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"text": doc},
                        {"cachePoint": {"type": "default"}},
                        {"text": INSTRUCTION.format(chunk=chunk)},
                    ],
                }
            ],
            inferenceConfig={"maxTokens": MAX_TOKENS, "temperature": 0},
        )
        u = resp.get("usage", {})
        with self._lock:
            self.usage.calls += 1
            self.usage.input += u.get("inputTokens", 0)
            self.usage.cache_write += u.get("cacheWriteInputTokens", 0)
            self.usage.cache_read += u.get("cacheReadInputTokens", 0)
            self.usage.output += u.get("outputTokens", 0)
        content = resp["output"]["message"]["content"]
        return " ".join("".join(b.get("text", "") for b in content).split())

    def _remember(self, key: str, context: str) -> None:
        assert self.cache_path is not None
        with self._lock:
            self._cache[key] = context
            with open(self.cache_path, "a") as f:
                f.write(json.dumps({"key": key, "context": context}) + "\n")

    async def _contexts(
        self, ticker: str, year: int, raw: Sequence[RawChunk], sections: Sequence[str]
    ) -> list[str]:
        wins = assign_windows(raw, sections)
        keys = [
            _key(self.model, PROMPT_VERSION, ticker, str(year), w, r.body)
            for r, w in zip(raw, wins, strict=True)
        ]
        out: list[str | None] = [self._cache.get(k) for k in keys]
        self.usage.cached += sum(c is not None for c in out)
        slots = asyncio.Semaphore(self.concurrency)

        async def one(i: int) -> None:
            async with slots:
                ctx = await asyncio.to_thread(
                    self._call, ticker, year, raw[i].item, wins[i], raw[i].body
                )
            self._remember(keys[i], ctx)
            out[i] = ctx

        todo = [i for i, c in enumerate(out) if c is None]
        # The first chunk of each window writes the cache; the rest then read it.
        firsts: dict[str, int] = {}
        for i in todo:
            firsts.setdefault(wins[i], i)
        await asyncio.gather(*(one(i) for i in firsts.values()))
        rest = [i for i in todo if i not in set(firsts.values())]
        await asyncio.gather(*(one(i) for i in rest))
        return [c or "" for c in out]

    def run(
        self, ticker: str, year: int, raw: Sequence[RawChunk], sections: Sequence[str]
    ) -> list[str]:
        before = self.usage.calls
        contexts = asyncio.run(self._contexts(ticker, year, raw, sections))
        print(
            f"  {ticker} FY{year}: {self.usage.calls - before} context(s) generated, "
            f"running cost ${self.usage.cost():.2f}",
            file=sys.stderr,
        )
        return contexts

    def summary(self) -> str:
        u = self.usage
        return (
            f"Contexts: {u.calls} generated, {u.cached} from cache "
            f"({self.cache_path}); tokens in {u.input:,}, cache write "
            f"{u.cache_write:,}, cache read {u.cache_read:,}, out {u.output:,}; "
            f"~${u.cost():.2f} with {self.model}"
        )


def estimate(raw: Sequence[RawChunk], sections: Sequence[str]) -> Usage:
    """Rough token counts for one filing (4 characters per token), for --dry-run."""
    wins = assign_windows(raw, sections)
    u = Usage(calls=len(raw))
    for w in set(wins):
        u.cache_write += len(w) // 4
    for r, w in zip(raw, wins, strict=True):
        u.cache_read += len(w) // 4
        u.input += (len(r.body) + len(INSTRUCTION) + len(SYSTEM)) // 4
        u.output += 80
    u.cache_read -= sum(len(w) // 4 for w in set(wins))  # first call per window writes
    return u
