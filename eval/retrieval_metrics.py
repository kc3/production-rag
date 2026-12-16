"""Retrieval-only metrics on the golden set: hit@6, MRR@20 and evidence recall@6.

No answer generation and no LLM judge: each question is embedded and searched,
and a retrieved chunk counts as relevant when it contains one of the row's
evidence quotes (whitespace-insensitive) and comes from the same company and
fiscal year. Matching on quote text, not chunk IDs, lets one golden set grade
any chunking strategy. Unanswerable rows are skipped (nothing to find).

    # Section-aware chunks in pgvector (task 4-6), dense only:
    python eval/retrieval_metrics.py --dataset eval/dataset.jsonl --out eval/retrieval.json

    # Same, but with each row's ticker/year as filters (an upper bound for Week 3's filter extraction):
    python eval/retrieval_metrics.py ... --filters oracle

    # Filters extracted from each question (task 1b), with one search per entity:
    python eval/retrieval_metrics.py ... --retriever hybrid --filters extracted

    # Hybrid candidates reranked by a cross-encoder (task 2):
    python eval/retrieval_metrics.py ... --retriever hybrid --filters extracted --rerank bedrock:cohere.rerank-v3-5:0
    python eval/retrieval_metrics.py ... --retriever hybrid --filters extracted --rerank local:BAAI/bge-reranker-v2-m3

    # Keyword-only or hybrid (dense + keyword, fused with RRF):
    python eval/retrieval_metrics.py ... --retriever keyword
    python eval/retrieval_metrics.py ... --retriever hybrid

    # Week 1 naive index (NumPy, 512-token chunks); build it for all tickers first:
    python eval/retrieval_metrics.py ... --retriever naive

Add --record to store the run in the eval_runs table.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HIT_K = 6  # chunks the LLM sees
DEPTH = 20  # chunks retrieved; MRR is 0 beyond this


@dataclass(frozen=True)
class Retrieved:
    ticker: str
    fiscal_year: int
    text: str


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def matches(chunk: Retrieved, ev: dict[str, Any]) -> bool:
    return (
        chunk.ticker == ev["ticker"]
        and chunk.fiscal_year == ev["fiscal_year"]
        and _norm(ev["quote"]) in _norm(chunk.text)
    )


def score_row(
    hits: Sequence[Retrieved], evidence: Sequence[dict[str, Any]], k: int = HIT_K
) -> dict[str, Any]:
    """Rank of the first relevant chunk, plus how much of the evidence the top k covers."""
    rank = next(
        (i for i, h in enumerate(hits, 1) if any(matches(h, ev) for ev in evidence)),
        None,
    )
    found = sum(1 for ev in evidence if any(matches(h, ev) for h in hits[:k]))
    return {
        "rank": rank,
        "hit": rank is not None and rank <= k,
        "rr": 1.0 / rank if rank else 0.0,
        "evidence_recall": found / len(evidence),
    }


def aggregate(scored: Sequence[dict[str, Any]], k: int = HIT_K) -> dict[str, Any]:
    def summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        return {
            "n": n,
            f"hit@{k}": round(sum(r["hit"] for r in rows) / n, 4),
            f"mrr@{DEPTH}": round(sum(r["rr"] for r in rows) / n, 4),
            f"evidence_recall@{k}": round(
                sum(r["evidence_recall"] for r in rows) / n, 4
            ),
        }

    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in scored:
        by_type[r["type"]].append(r)
    return {
        **summary(scored),
        "by_type": {t: summary(rs) for t, rs in sorted(by_type.items())},
    }


def load_rows(path: str | Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]
    return [r for r in rows if r.get("type") != "unanswerable" and r.get("evidence")]


def _as_tuple(value: Any) -> tuple | None:
    if value is None:
        return None
    return tuple(value) if isinstance(value, list) else (value,)


# --- Retrievers -----------------------------------------------------------------


def _p50_p95(values: Sequence[float]) -> dict[str, int]:
    if not values:
        return {}
    return {
        "p50": round(statistics.median(values)),
        "p95": round(statistics.quantiles(values, n=20)[-1])
        if len(values) > 1
        else round(values[0]),
    }


class TimedReranker:
    """Delegates to a reranker and records each call's wall time in ms.

    Per-entity questions make one rerank call per (company, year), so slow calls
    here (throttling, retries) show up as a long tail even when the median is fine.
    """

    def __init__(self, inner: Any) -> None:
        self.inner, self.model, self.calls_ms = inner, inner.model, []

    async def score(self, question: str, texts: Sequence[str]) -> list[float]:
        started = time.perf_counter()
        try:
            return await self.inner.score(question, texts)
        finally:
            self.calls_ms.append((time.perf_counter() - started) * 1000)


def retrieve_db(
    rows: Sequence[dict[str, Any]], args: argparse.Namespace
) -> list[list[Retrieved]]:
    """Dense (pgvector), keyword (full text) or hybrid (both, fused with RRF) search in Postgres."""
    from rag_app.providers.embed import get_embedder
    from rag_app.retrieval.filters import extract_filters
    from rag_app.retrieval.hybrid import HybridRetriever, open_pool, search_per_entity
    from rag_app.retrieval.keyword import keyword_search
    from rag_app.retrieval.rerank import RerankingRetriever, get_reranker
    from rag_app.retrieval.vector import Filters, VectorRetriever

    embedder = None if args.retriever == "keyword" else get_embedder(args.embedder)
    args.embedder = embedder.model if embedder else None
    reranker = get_reranker(args.rerank)
    args.rerank = reranker.model if reranker else "none"
    if reranker:
        reranker = TimedReranker(reranker)
    args.latencies_ms = []
    args.rerank_calls_ms = []

    async def run() -> list[list[Retrieved]]:
        pool = await open_pool()
        try:
            if reranker:  # load the model / open the connection outside the timings
                await reranker.score("warm up", ["warm up"])
                reranker.calls_ms.clear()
            out = []
            for row in rows:
                q = row["question"]
                filters = None
                if args.filters == "oracle":
                    filters = Filters(
                        tickers=_as_tuple(row.get("ticker")),
                        fiscal_years=_as_tuple(row.get("fiscal_year")),
                    )
                elif args.filters == "extracted":
                    filters = extract_filters(q)
                async with pool.connection() as conn:
                    if args.retriever == "hybrid":
                        retriever = HybridRetriever(pool, embedder, args.chunker)

                        async def search(question, k, f, r=retriever):
                            return [x.hit for x in await r.search(question, k, f)]

                    elif args.retriever == "keyword":

                        async def search(question, k, f, c=conn):
                            return await keyword_search(c, question, args.chunker, k, f)

                    else:
                        search = VectorRetriever(conn, embedder, args.chunker).search
                    if reranker:
                        search = RerankingRetriever(
                            search, reranker, args.depth, args.batch_rerank
                        ).search
                    started = time.perf_counter()
                    if args.per_entity:
                        hits = await search_per_entity(search, q, args.depth, filters)
                    else:
                        hits = await search(q, args.depth, filters)
                    args.latencies_ms.append((time.perf_counter() - started) * 1000)
                    hits = [getattr(h, "hit", h) for h in hits]
                out.append([Retrieved(h.ticker, h.fiscal_year, h.text) for h in hits])
            if reranker:
                args.rerank_calls_ms = reranker.calls_ms
                args.rerank_retries = getattr(reranker.inner, "retries", None)
            return out
        finally:
            await pool.close()

    return asyncio.run(run())


def retrieve_naive(
    rows: Sequence[dict[str, Any]], args: argparse.Namespace
) -> list[list[Retrieved]]:
    from rag_app.naive.pipeline import EMBED_MODEL, NaivePipeline

    if args.filters != "none":
        raise SystemExit("--filters is not supported with --retriever naive")
    if args.rerank != "none":
        raise SystemExit("--rerank is not supported with --retriever naive")
    pipe = NaivePipeline()
    args.embedder, args.chunker = f"naive:{EMBED_MODEL}", "fixed-512"
    return [
        [
            Retrieved(c.ticker, c.fiscal_year, c.text)
            for c, _ in pipe.retrieve(row["question"], args.depth)
        ]
        for row in rows
    ]


def record(metrics: dict[str, Any], args: argparse.Namespace) -> None:
    import psycopg
    from psycopg.types.json import Jsonb

    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    config = {
        "kind": "retrieval",
        "retriever": args.retriever,
        "chunker": args.chunker,
        "filters": args.filters,
        "per_entity": args.per_entity,
        "rerank": args.rerank,
        "depth": args.depth,
        "batch_rerank": args.batch_rerank,
        **getattr(args, "extra_config", {}),
    }
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        conn.execute(
            "INSERT INTO eval_runs (git_sha, profile, dataset, config, metrics) VALUES (%s, %s, %s, %s, %s)",
            (sha or None, args.embedder, args.dataset, Jsonb(config), Jsonb(metrics)),
        )


def filter_accuracy(path: str | Path) -> dict[str, dict[str, int]]:
    """Extracted vs labelled ticker/year on every golden row, unanswerable ones included.

    "none" = nothing extracted (no filter applied, recall is safe); "wrong" = a filter
    that disagrees with the label (can hide the evidence). Questions about years
    outside the corpus are labelled None and count as "wrong" by design.
    """
    from rag_app.retrieval.filters import extract_filters

    def norm(v: Any) -> tuple | None:
        return None if v is None else tuple(sorted(v if isinstance(v, list) else [v]))

    out = {f: {"exact": 0, "none": 0, "wrong": 0} for f in ("ticker", "year")}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        got = extract_filters(row["question"])
        for field, value, label in (
            ("ticker", got.tickers, norm(row.get("ticker"))),
            ("year", got.fiscal_years, norm(row.get("fiscal_year"))),
        ):
            out[field][
                "exact" if value == label else "none" if value is None else "wrong"
            ] += 1
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="eval/dataset.jsonl")
    ap.add_argument("--out", default="eval/retrieval.json")
    ap.add_argument(
        "--retriever",
        choices=["pgvector", "keyword", "hybrid", "naive"],
        default="pgvector",
        help="pgvector = dense only; keyword = full text only; hybrid = both fused with RRF",
    )
    ap.add_argument("--embedder", help='e.g. "ollama:bge-m3"; defaults to RAG_EMBEDDER')
    ap.add_argument("--chunker", default="section-800")
    ap.add_argument(
        "--filters",
        choices=["none", "extracted", "oracle"],
        default="none",
        help="none; extracted from the question (rag_app.retrieval.filters); oracle = row labels",
    )
    ap.add_argument(
        "--oracle-filters", action="store_true", help="Same as --filters oracle"
    )
    ap.add_argument(
        "--no-per-entity",
        dest="per_entity",
        action="store_false",
        help="Single search even when filters name several companies or years",
    )
    ap.add_argument(
        "--rerank",
        default="none",
        help='Rerank each search\'s candidates, e.g. "bedrock:cohere.rerank-v3-5:0" or "local:BAAI/bge-reranker-v2-m3"',
    )
    ap.add_argument("--depth", type=int, default=DEPTH)
    ap.add_argument(
        "--no-batch-rerank",
        dest="batch_rerank",
        action="store_false",
        help="One rerank call per entity instead of one per question",
    )
    ap.add_argument("--record", action="store_true", help="Store the run in eval_runs")
    return ap


def evaluate(args: argparse.Namespace, quiet: bool = False) -> dict[str, Any]:
    """Run one retrieval config; write --out and its .detail.jsonl; return the result."""
    if args.oracle_filters:
        args.filters = "oracle"
    args.oracle_filters = args.filters == "oracle"

    rows = load_rows(args.dataset)
    fetch = retrieve_naive if args.retriever == "naive" else retrieve_db
    all_hits = fetch(rows, args)

    scored, detail = [], []
    for row, hits in zip(rows, all_hits, strict=True):
        s = {**score_row(hits, row["evidence"]), "type": row.get("type", "single_fact")}
        scored.append(s)
        detail.append(
            {
                "id": row.get("id"),
                **s,
                "top": [f"{h.ticker} FY{h.fiscal_year}" for h in hits[:HIT_K]],
            }
        )

    metrics = aggregate(scored)
    if args.filters == "extracted":
        metrics["filter_accuracy"] = filter_accuracy(args.dataset)
    lat = getattr(args, "latencies_ms", [])
    if lat:
        metrics["latency_ms"] = _p50_p95(lat)
    calls = getattr(args, "rerank_calls_ms", [])
    if calls:
        metrics["rerank_call_ms"] = {**_p50_p95(calls), "calls": len(calls)}
        retries = getattr(args, "rerank_retries", None)
        if retries is not None:
            metrics["rerank_call_ms"]["retries"] = retries
    result = {
        "retriever": args.retriever,
        "embedder": args.embedder,
        "chunker": args.chunker,
        "filters": args.filters,
        "per_entity": args.per_entity,
        "rerank": getattr(args, "rerank", "none"),
        **metrics,
    }
    out = Path(args.out)
    out.write_text(json.dumps(result, indent=2) + "\n")
    with open(out.with_suffix(".detail.jsonl"), "w") as f:
        f.writelines(json.dumps(d) + "\n" for d in detail)

    if not quiet:
        print(json.dumps(result, indent=2))
    misses = [d["id"] for d in detail if not d["hit"]]
    if misses:
        print(f"Not in top {HIT_K}: {', '.join(misses)}", file=sys.stderr)
    if args.record:
        record(metrics, args)
        print("Recorded in eval_runs", file=sys.stderr)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    evaluate(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
