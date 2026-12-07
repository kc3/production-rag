"""Question in, cited answer out: filters → hybrid retrieval → rerank → abstain gate → LLM → citation check.

    python -m rag_app.generation.chain "How many people did Microsoft employ at the end of fiscal 2025?"
    python -m rag_app.generation.chain --calibrate     # top reranker score per golden question

The abstain gate refuses without calling the LLM when retrieval found nothing
(a year outside the corpus) or when the best reranker score is below
RAG_MIN_RERANK_SCORE. Otherwise the LLM decides, and must reply with exactly
NOT_FOUND when the passages do not answer. An answer with no valid citation is
refused too: every answer the API returns is grounded in a passage it can show.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from rag_app.generation.citations import Validation, strip_invalid, validate
from rag_app.generation.prompts import NOT_FOUND, SYSTEM_PROMPT, user_message
from rag_app.providers.llm import ChatModel, Completion
from rag_app.retrieval.filters import extract_filters, split_entities
from rag_app.retrieval.hybrid import search_per_entity
from rag_app.retrieval.vector import Filters, Hit
from rag_app.telemetry import clean_attrs, set_attrs, span, tracer

TOP_K = 6  # passages the LLM sees
MAX_TOKENS = 800


@dataclass(frozen=True)
class Source:
    n: int  # passage number the answer cites
    chunk_id: int
    ticker: str
    fiscal_year: int
    item: str | None
    heading: str | None
    score: float | None  # reranker score, when reranked


@dataclass
class Answer:
    question: str
    text: str
    refused: bool
    reason: str | None  # no_passages | low_score | model | uncited; None when answered
    passages: list[Source] = field(default_factory=list)
    cited: list[int] = field(default_factory=list)
    validation: Validation | None = None
    filters: dict[str, Any] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)
    usage: dict[str, int | None] = field(default_factory=dict)
    contexts: list[str] = field(default_factory=list)  # passage texts, for Ragas

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.validation:
            d["validation"]["ok"] = self.validation.ok
        return d


def _min_score_from_env() -> float | None:
    value = os.environ.get("RAG_MIN_RERANK_SCORE")
    return float(value) if value else None


class RagPipeline:
    """`search` is any retriever's search(question, k, filters); `llm` is a ChatModel."""

    def __init__(
        self,
        search: Callable[[str, int, Filters | None], Awaitable[Sequence[Any]]],
        llm: ChatModel,
        k: int = TOP_K,
        min_score: float | None = None,
    ) -> None:
        self.search, self.llm, self.k, self.min_score = search, llm, k, min_score
        self.profile = (
            llm.model
        )  # build_pipeline sets the full stack, for logs and the cache

    async def retrieve(self, question: str) -> tuple[Filters, list[Any]]:
        filters = extract_filters(question)
        return filters, list(
            await search_per_entity(self.search, question, self.k, filters)
        )

    async def prepare(self, question: str) -> tuple[Answer, list[Hit]]:
        """Retrieve and run the abstain gate. A set `reason` means refused before the LLM."""
        t0 = time.perf_counter()
        with span("rag.retrieve") as s:
            filters, results = await self.retrieve(question)
            hits: list[Hit] = [getattr(r, "hit", r) for r in results]
            scores = [r.score if hasattr(r, "first_rank") else None for r in results]
            out = Answer(
                question,
                NOT_FOUND,
                True,
                None,
                [
                    Source(
                        n, h.chunk_id, h.ticker, h.fiscal_year, h.item, h.heading, sc
                    )
                    for n, (h, sc) in enumerate(zip(hits, scores, strict=True), 1)
                ],
                filters={
                    "tickers": filters.tickers,
                    "fiscal_years": filters.fiscal_years,
                },
                contexts=[h.text for h in hits],
            )
            top = max((sc for sc in scores if sc is not None), default=None)
            if not hits:
                out.reason = "no_passages"
            elif (
                self.min_score is not None and top is not None and top < self.min_score
            ):
                out.reason = "low_score"
            set_attrs(
                s,
                **{
                    "rag.filter.tickers": filters.tickers,
                    "rag.filter.fiscal_years": filters.fiscal_years,
                    "rag.entities": max(1, len(split_entities(filters))),
                    "rag.passages": len(hits),
                    "rag.top_score": top,
                    "rag.gate": out.reason or "pass",
                },
            )
        out.timings_ms["retrieve"] = round((time.perf_counter() - t0) * 1000)
        return out, hits

    def _gen_attrs(self) -> dict[str, Any]:
        """OpenTelemetry GenAI semantic conventions."""
        return {
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": getattr(self.llm, "provider", None),
            "gen_ai.request.model": self.llm.model,
            "gen_ai.request.max_tokens": MAX_TOKENS,
            "gen_ai.request.temperature": 0,
        }

    @staticmethod
    def _usage_attrs(completion: Completion) -> dict[str, Any]:
        return {
            "gen_ai.usage.input_tokens": completion.input_tokens,
            "gen_ai.usage.output_tokens": completion.output_tokens,
            "gen_ai.response.finish_reasons": [completion.stop_reason]
            if completion.stop_reason
            else None,
        }

    def finish(self, out: Answer, completion: Completion, generate_ms: float) -> Answer:
        """Turn the model's reply into the final answer: refusal, citation check, cleanup."""
        out.timings_ms["generate"] = round(generate_ms)
        out.usage = {
            "input_tokens": completion.input_tokens,
            "output_tokens": completion.output_tokens,
        }
        text = completion.text.strip()
        if text.startswith(NOT_FOUND):
            out.reason = "model"
        else:
            out.validation = validate(text, out.contexts)
            if not out.validation.grounded:
                out.reason = "uncited"
            else:
                out.text = strip_invalid(text, len(out.contexts))
                out.refused, out.cited = False, out.validation.cited
        return out

    @staticmethod
    def outcome_attrs(out: Answer) -> dict[str, Any]:
        v = out.validation
        return {
            "rag.refused": out.refused,
            "rag.refusal_reason": out.reason,
            "rag.cited": len(out.cited),
            "rag.citations_valid": None if v is None else not (v.invalid or v.uncited),
            "rag.unverified_numbers": None if v is None else len(v.unverified_numbers),
        }

    async def answer(self, question: str) -> Answer:
        with span("rag.answer") as root:
            out, hits = await self.prepare(question)
            if not out.reason:
                t = time.perf_counter()
                with span("gen_ai.chat", **self._gen_attrs()) as s:
                    completion = await self.llm.complete(
                        SYSTEM_PROMPT, user_message(question, hits), MAX_TOKENS
                    )
                    set_attrs(s, **self._usage_attrs(completion))
                self.finish(out, completion, (time.perf_counter() - t) * 1000)
            set_attrs(root, **self.outcome_attrs(out))
            return out

    async def stream(self, question: str) -> AsyncIterator[tuple[str, Any]]:
        """Events for the API: ("sources", Answer) once retrieval is done, ("delta", str)
        per text fragment, then ("done", Answer). The final Answer is authoritative: a
        streamed reply that fails the citation check ends as a refusal.

        No span is kept current across a yield (the consumer may stop iterating at any
        point); the generation span is started and ended explicitly."""
        out, hits = await self.prepare(question)
        yield "sources", out
        if not out.reason:
            t = time.perf_counter()
            user = user_message(question, hits)
            gen = tracer.start_span(
                "gen_ai.chat", attributes=clean_attrs(self._gen_attrs())
            )
            try:
                stream = getattr(self.llm, "stream", None)
                if stream is None:  # a ChatModel without streaming: one delta
                    completion = await self.llm.complete(
                        SYSTEM_PROMPT, user, MAX_TOKENS
                    )
                    yield "delta", completion.text
                else:
                    completion = Completion("")
                    async for piece in stream(SYSTEM_PROMPT, user, MAX_TOKENS):
                        if isinstance(piece, Completion):
                            completion = piece
                        else:
                            if "first_token" not in out.timings_ms:
                                ttft = round((time.perf_counter() - t) * 1000)
                                out.timings_ms["first_token"] = ttft
                                gen.set_attribute("rag.time_to_first_token_ms", ttft)
                            yield "delta", piece
                set_attrs(gen, **self._usage_attrs(completion))
            except BaseException as exc:
                gen.record_exception(exc)
                gen.set_status(Status(StatusCode.ERROR))
                raise
            finally:
                gen.end()
            self.finish(out, completion, (time.perf_counter() - t) * 1000)
        set_attrs(trace.get_current_span(), **self.outcome_attrs(out))
        yield "done", out


async def build_pipeline(
    pool: Any, rerank_spec: str | None = None, llm_spec: str | None = None
) -> RagPipeline:
    """The production stack from env settings: hybrid retrieval, reranker, chat model."""
    from rag_app.providers.embed import get_embedder
    from rag_app.providers.llm import get_chat_model
    from rag_app.retrieval.hybrid import HybridRetriever
    from rag_app.retrieval.rerank import RerankingRetriever, get_reranker

    embedder = get_embedder()
    search: Any = HybridRetriever(pool, embedder).search
    reranker = get_reranker(rerank_spec)
    if reranker:
        search = RerankingRetriever(search, reranker).search
    pipe = RagPipeline(
        search,
        get_chat_model(llm_spec),
        min_score=_min_score_from_env() if reranker else None,
    )
    pipe.profile = " | ".join(
        [embedder.model, reranker.model if reranker else "no-rerank", pipe.llm.model]
    )
    return pipe


async def calibrate(pipe: RagPipeline, dataset: str) -> None:
    """Print the top reranker score for each golden question, to choose RAG_MIN_RERANK_SCORE."""
    rows = [
        json.loads(line)
        for line in Path(dataset).read_text().splitlines()
        if line.strip()
    ]
    found: dict[bool, list[float]] = {True: [], False: []}
    print(f"{'id':10} {'type':14} top score")
    for row in rows:
        _, results = await pipe.retrieve(row["question"])
        scores = [r.score for r in results if hasattr(r, "first_rank")]
        top = max(scores) if scores else None
        answerable = row.get("type") != "unanswerable"
        if top is not None:
            found[answerable].append(top)
        print(
            f"{row['id']:10} {row.get('type', ''):14} {'no passages' if top is None else f'{top:.4f}'}"
        )
    if found[True]:
        lowest = min(found[True])
        caught = sum(s < lowest for s in found[False])
        print(
            f"\nLowest answerable top score: {lowest:.4f}. A threshold just below it refuses "
            f"{caught} of {len(found[False])} unanswerable questions that retrieved passages, "
            "without an LLM call."
        )


async def _cli(args: argparse.Namespace) -> None:
    from rag_app.retrieval.hybrid import open_pool

    pool = await open_pool()
    try:
        pipe = await build_pipeline(pool, args.rerank, args.llm)
        if args.calibrate:
            await calibrate(pipe, args.dataset)
            return
        ans = await pipe.answer(args.question)
    finally:
        await pool.close()
    if args.json:
        print(json.dumps(ans.to_dict(), indent=2, default=str))
        return
    print(ans.text)
    print(f"\n{'Refused: ' + ans.reason if ans.refused else 'Sources:'}")
    for s in ans.passages:
        mark = "*" if s.n in ans.cited else " "
        score = f"{s.score:.3f}" if s.score is not None else "-"
        print(
            f" {mark}[{s.n}] {s.ticker} FY{s.fiscal_year} Item {s.item}  {score}  {(s.heading or '')[:70]}"
        )
    if ans.validation and not ans.validation.ok:
        v = ans.validation
        print(
            f"\nCitation check: invalid={v.invalid} uncited={v.uncited} unverified={v.unverified_numbers}"
        )
    print(f"\nTimings: {ans.timings_ms}  Tokens: {ans.usage}")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rag_app.generation.chain")
    ap.add_argument("question", nargs="?")
    ap.add_argument(
        "--rerank", help="Default RAG_RERANKER or bedrock:cohere.rerank-v3-5:0"
    )
    ap.add_argument("--llm", help="Default RAG_LLM, e.g. ollama:qwen2.5:7b")
    ap.add_argument("--json", action="store_true", help="Print the full Answer as JSON")
    ap.add_argument(
        "--calibrate",
        action="store_true",
        help="Top reranker score per golden question",
    )
    ap.add_argument("--dataset", default="eval/dataset.jsonl")
    args = ap.parse_args(argv)
    if not args.question and not args.calibrate:
        ap.error("give a question, or --calibrate")
    asyncio.run(_cli(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
