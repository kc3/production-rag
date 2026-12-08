"""Rerankers: score each (question, chunk) pair together and reorder the candidates.

Hybrid retrieval ranks chunks without ever reading the question and a chunk side
by side: the embedding compares two vectors made separately, full text counts
shared words, and RRF only sees ranks. A cross-encoder reads both in one pass, so
it can tell "Meta's headcount in 2025" from a chunk that merely mentions Meta and
2025. It is too slow to run over the whole corpus, so it reorders the 20
candidates that hybrid retrieval returns, and the top 6 go to the LLM.

Pick one with a spec string, "<provider>:<model>", from RAG_RERANKER or the CLI:

    bedrock:cohere.rerank-v3-5:0     (default; Cohere Rerank 3.5 on Bedrock, IAM auth, no API key)
    local:BAAI/bge-reranker-v2-m3    (cross-encoder on your machine; needs the "local" extra,
                                     and downloads ~2.3 GB of weights on first use)
    cohere:rerank-v3.5               (Cohere's own API; needs COHERE_API_KEY)
    none                             (no reranking)

For multi-entity questions, wrap the retriever before `search_per_entity`, so each
company or year is reranked within its own candidates and still gets its slots:

    reranked = RerankingRetriever(hybrid.search, get_reranker())
    hits = await search_per_entity(reranked.search, question, 6, filters)

`search_per_entity` hands the entities to `RerankingRetriever.search_entities`, which
fetches every entity's candidates concurrently and scores them all in ONE reranker
call, then picks each entity's top chunks from its own candidates before the
interleave. Scores and selection are the same as one call per entity; the call
count drops to one per question, which avoids bursts of concurrent requests that
Bedrock throttles.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from opentelemetry import trace

from rag_app.retrieval.vector import Filters, Hit
from rag_app.telemetry import set_attrs, span

DEFAULT_SPEC = "bedrock:cohere.rerank-v3-5:0"
DEPTH = 20  # candidates reranked per search


class Reranker(Protocol):
    model: str

    async def score(self, question: str, texts: Sequence[str]) -> list[float]:
        """One relevance score per text, in input order. Higher = more relevant."""
        ...


@dataclass(frozen=True)
class RerankedHit:
    candidate: Any  # the Hit or FusedHit that went in
    score: float  # reranker score; scales differ between models
    first_rank: int  # rank before reranking, 1-based

    @property
    def hit(self) -> Hit:
        return getattr(self.candidate, "hit", self.candidate)


async def rerank(
    reranker: Reranker, question: str, candidates: Sequence[Any], top_n: int
) -> list[RerankedHit]:
    """Score every candidate against the question and keep the best `top_n`.

    Ties keep the original order, so a reranker that cannot tell two chunks apart
    defers to retrieval.
    """
    if not candidates:
        return []
    texts = [getattr(c, "hit", c).text for c in candidates]
    scores = await reranker.score(question, texts)
    if len(scores) != len(candidates):
        raise ValueError(
            f"{reranker.model} returned {len(scores)} scores for {len(candidates)} texts"
        )
    order = sorted(range(len(candidates)), key=lambda i: (-scores[i], i))
    return [RerankedHit(candidates[i], scores[i], i + 1) for i in order[:top_n]]


class RerankingRetriever:
    """Wraps any retriever's `search`: fetch `depth` candidates, rerank, return the top k."""

    def __init__(
        self,
        search: Callable[[str, int, Filters | None], Awaitable[Sequence[Any]]],
        reranker: Reranker,
        depth: int = DEPTH,
        batch_entities: bool = True,
    ) -> None:
        self.base, self.reranker, self.depth = search, reranker, depth
        self.batch_entities = batch_entities

    async def search(
        self, question: str, k: int = 6, filters: Filters | None = None
    ) -> list[RerankedHit]:
        candidates = await self.base(question, max(self.depth, k), filters)
        attrs = {
            "rag.rerank_model": self.reranker.model,
            "rag.candidates": len(candidates),
        }
        with span("rerank", **attrs) as s:
            out = await rerank(self.reranker, question, candidates, k)
            set_attrs(s, **{"rag.top_score": out[0].score if out else None})
            return out

    async def search_entities(
        self, question: str, k: int, entities: Sequence[Filters]
    ) -> list[RerankedHit]:
        """Per-entity candidates, one reranker call for all of them, per-entity top k, interleaved.

        Each entity keeps its own slots: a chunk is ranked only against the other
        candidates of its entity, exactly as with one call per entity.
        """
        from rag_app.retrieval.hybrid import interleave  # hybrid imports vector, not us

        if not self.batch_entities:
            rankings = await asyncio.gather(
                *(self.search(question, k, e) for e in entities)
            )
            return interleave(rankings, k)
        depth = max(self.depth, k)
        groups = await asyncio.gather(
            *(self.base(question, depth, e) for e in entities)
        )
        flat = [c for g in groups for c in g]
        attrs = {
            "rag.rerank_model": self.reranker.model,
            "rag.candidates": len(flat),
            "rag.entities": len(entities),
        }
        with span("rerank", **attrs) as s:
            if not flat:
                return []
            texts = [getattr(c, "hit", c).text for c in flat]
            scores = await self.reranker.score(question, texts)
            if len(scores) != len(flat):
                raise ValueError(
                    f"{self.reranker.model} returned {len(scores)} scores for {len(flat)} texts"
                )
            rankings, start = [], 0
            for g in groups:
                sc = scores[start : start + len(g)]
                order = sorted(range(len(g)), key=lambda i: (-sc[i], i))
                rankings.append([RerankedHit(g[i], sc[i], i + 1) for i in order[:k]])
                start += len(g)
            out = interleave(rankings, k)
            set_attrs(s, **{"rag.top_score": max((r.score for r in out), default=None)})
            return out


def _aligned(results: Sequence[tuple[int, float]], n: int) -> list[float]:
    """Index/score pairs (Cohere's response shape) back into input order."""
    scores = [float("-inf")] * n
    for index, score in results:
        scores[index] = float(score)
    return scores


class CrossEncoderReranker:
    """A sentence-transformers cross-encoder, run in a worker thread so the event loop stays free.

    The model loads on first use. One lock serialises calls: the model is not
    re-entrant on a GPU, and concurrent requests would only queue on it anyway.
    """

    def __init__(
        self,
        model: str = "BAAI/bge-reranker-v2-m3",
        max_length: int = 1024,  # ~800-token chunks plus the question fit
        batch_size: int = 8,
        device: str | None = None,  # None = cuda, then mps (Apple GPU), then cpu
    ) -> None:
        self.model, self.max_length, self.batch_size, self.device = (
            model,
            max_length,
            batch_size,
            device,
        )
        self._encoder: Any = None
        self._lock = threading.Lock()

    def _score(self, question: str, texts: list[str]) -> list[float]:
        with self._lock:
            if self._encoder is None:
                try:
                    from sentence_transformers import CrossEncoder
                except ImportError as exc:
                    raise RuntimeError(
                        "The local reranker needs the 'local' extra: uv sync --extra dev --extra local"
                    ) from exc

                self._encoder = CrossEncoder(
                    self.model, max_length=self.max_length, device=self.device
                )
            scores = self._encoder.predict(
                [(question, t) for t in texts],
                batch_size=self.batch_size,
                show_progress_bar=False,
            )
        return [float(s) for s in scores]

    async def score(self, question: str, texts: Sequence[str]) -> list[float]:
        return await asyncio.to_thread(self._score, question, list(texts))


class BedrockCohereReranker:
    """Cohere Rerank 3.5 through Bedrock's InvokeModel: IAM auth, billed per query on AWS."""

    def __init__(self, model: str = "cohere.rerank-v3-5:0", client: Any = None) -> None:
        if client is None:
            import boto3
            from botocore.config import Config

            client = boto3.client(
                "bedrock-runtime",
                config=Config(retries={"max_attempts": 8, "mode": "adaptive"}),
            )
        self.model, self.client = model, client
        self.retries = 0  # throttled/failed attempts botocore retried, across all calls

    def _score(self, question: str, texts: list[str]) -> list[float]:
        body = json.dumps(
            {
                "query": question,
                "documents": texts,
                "top_n": len(texts),
                "api_version": 2,
            }
        )
        resp = self.client.invoke_model(
            modelId=self.model,
            body=body,
            contentType="application/json",
            accept="application/json",
        )
        retries = resp.get("ResponseMetadata", {}).get("RetryAttempts", 0) or 0
        self.retries += retries
        if retries:  # to_thread copies the context, so this is the rerank span
            trace.get_current_span().set_attribute("rag.rerank_retries", retries)
        results = json.loads(resp["body"].read())["results"]
        return _aligned(
            [(r["index"], r["relevance_score"]) for r in results], len(texts)
        )

    async def score(self, question: str, texts: Sequence[str]) -> list[float]:
        return await asyncio.to_thread(self._score, question, list(texts))


class CohereReranker:
    """Cohere's own API, for running outside AWS."""

    def __init__(self, model: str = "rerank-v3.5", client: Any = None) -> None:
        if client is None:
            import cohere

            key = os.environ.get("COHERE_API_KEY")
            if not key:
                raise SystemExit(
                    "Set COHERE_API_KEY, or use bedrock:cohere.rerank-v3-5:0"
                )
            client = cohere.AsyncClientV2(api_key=key)
        self.model, self.client = model, client

    async def score(self, question: str, texts: Sequence[str]) -> list[float]:
        resp = await self.client.rerank(
            model=self.model, query=question, documents=list(texts), top_n=len(texts)
        )
        return _aligned(
            [(r.index, r.relevance_score) for r in resp.results], len(texts)
        )


def get_reranker(spec: str | None = None) -> Reranker | None:
    """A reranker from "<provider>:<model>", RAG_RERANKER, or the default. "none" returns None."""
    spec = spec or os.environ.get("RAG_RERANKER") or DEFAULT_SPEC
    if spec == "none":
        return None
    provider, _, model = spec.partition(":")
    if provider == "local":
        return CrossEncoderReranker(model or "BAAI/bge-reranker-v2-m3")
    if provider == "bedrock":
        if model and not model.startswith("cohere.rerank"):
            raise ValueError(
                f"Unsupported Bedrock reranker {model!r}; use cohere.rerank-v3-5:0"
            )
        return BedrockCohereReranker(model or "cohere.rerank-v3-5:0")
    if provider == "cohere":
        return CohereReranker(model or "rerank-v3.5")
    raise ValueError(
        f"Unknown reranker {spec!r}; expected local:, bedrock:, cohere: or none"
    )


async def _cli(args: argparse.Namespace) -> None:
    from rag_app.providers.embed import get_embedder
    from rag_app.retrieval.filters import extract_filters
    from rag_app.retrieval.hybrid import HybridRetriever, open_pool, search_per_entity

    reranker = get_reranker(args.rerank)
    if reranker is None:
        raise SystemExit(
            "Pick a reranker with --rerank; use rag_app.retrieval.hybrid for none"
        )
    filters = extract_filters(args.question)
    print(f"Filters: tickers={filters.tickers} years={filters.fiscal_years}")
    embedder = get_embedder(args.embedder)
    pool = await open_pool()
    try:
        hybrid = HybridRetriever(pool, embedder)
        reranked = RerankingRetriever(hybrid.search, reranker, args.depth)
        await reranker.score(
            "warm up", ["warm up"]
        )  # model load / connection, not timed
        started = time.perf_counter()
        hits = await search_per_entity(reranked.search, args.question, args.k, filters)
        ms = (time.perf_counter() - started) * 1000
    finally:
        await pool.close()
    print(
        f"{len(hits)} hit(s) in {ms:.0f} ms (hybrid top {args.depth} → {reranker.model})\n"
    )
    for n, r in enumerate(hits, 1):
        h = r.hit
        body = h.text.split("\n\n", 1)[-1].replace("\n", " ")
        print(
            f"{n:2}. score {r.score:.4f} (was #{r.first_rank})  {h.ticker} FY{h.fiscal_year} Item {h.item}"
        )
        print(f"    {(h.heading or '')[:90]}")
        print(f"    {body[:160]}...\n")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rag_app.retrieval.rerank")
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=6)
    ap.add_argument(
        "--depth", type=int, default=DEPTH, help="Candidates reranked per search"
    )
    ap.add_argument(
        "--rerank",
        help=f'e.g. "local:BAAI/bge-reranker-v2-m3"; default RAG_RERANKER or {DEFAULT_SPEC}',
    )
    ap.add_argument("--embedder", help='Defaults to RAG_EMBEDDER, e.g. "ollama:bge-m3"')
    asyncio.run(_cli(ap.parse_args(argv)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
