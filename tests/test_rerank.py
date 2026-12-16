"""Tests for rerankers. All offline: fake scorers and fake Bedrock/Cohere clients."""

import asyncio
import io
import json
from types import SimpleNamespace

import pytest

from rag_app.retrieval import rerank as R
from rag_app.retrieval.hybrid import FusedHit, interleave, search_per_entity
from rag_app.retrieval.vector import Filters, Hit


def hit(cid: int, text: str, ticker: str = "META", year: int = 2025) -> Hit:
    return Hit(cid, ticker, year, "7", None, text, 0.0)


class WordOverlap:
    """Scores a text by how many question words it contains."""

    model = "fake-overlap"

    def __init__(self) -> None:
        self.calls: list[int] = []

    async def score(self, question, texts):
        self.calls.append(len(texts))
        words = set(question.lower().split())
        return [float(len(words & set(t.lower().split()))) for t in texts]


def test_rerank_reorders_and_remembers_first_rank():
    cands = [
        hit(1, "revenue rose"),
        hit(2, "headcount was 78,865"),
        hit(3, "headcount grew"),
    ]
    out = asyncio.run(R.rerank(WordOverlap(), "how did headcount grew", cands, 2))
    assert [r.hit.chunk_id for r in out] == [3, 2]
    assert [r.first_rank for r in out] == [3, 2]
    assert out[0].score == 2.0


def test_rerank_ties_keep_retrieval_order():
    cands = [hit(5, "a"), hit(6, "b"), hit(7, "c")]
    out = asyncio.run(R.rerank(WordOverlap(), "zzz", cands, 3))
    assert [r.hit.chunk_id for r in out] == [5, 6, 7]


def test_rerank_unwraps_fused_hits_and_handles_empty():
    fused = [
        FusedHit(hit(1, "x"), 0.1, {"dense": 1}),
        FusedHit(hit(2, "headcount"), 0.05, {"keyword": 1}),
    ]
    out = asyncio.run(R.rerank(WordOverlap(), "headcount", fused, 2))
    assert out[0].candidate is fused[1] and out[0].hit.chunk_id == 2
    assert asyncio.run(R.rerank(WordOverlap(), "q", [], 6)) == []


def test_rerank_rejects_wrong_score_count():
    class Broken:
        model = "broken"

        async def score(self, question, texts):
            return [1.0]

    with pytest.raises(ValueError, match="1 scores for 2"):
        asyncio.run(R.rerank(Broken(), "q", [hit(1, "a"), hit(2, "b")], 2))


def test_reranking_retriever_fetches_depth_and_returns_k():
    asked = {}

    async def base(question, k, filters):
        asked["k"], asked["filters"] = k, filters
        return [hit(i, "headcount" if i == 19 else "noise") for i in range(1, k + 1)]

    scorer = WordOverlap()
    f = Filters(tickers=("META",))
    out = asyncio.run(
        R.RerankingRetriever(base, scorer, depth=20).search("headcount", 6, f)
    )
    assert asked == {"k": 20, "filters": f}
    assert scorer.calls == [20]
    assert len(out) == 6 and out[0].hit.chunk_id == 19 and out[0].first_rank == 19


def test_per_entity_reranks_within_each_entity_then_interleaves():
    corpus = {
        2024: [
            hit(1, "meta revenue", year=2024),
            hit(2, "meta headcount 2024", year=2024),
        ],
        2025: [
            hit(3, "meta capex", year=2025),
            hit(4, "meta headcount 2025", year=2025),
        ],
    }

    async def base(question, k, filters):
        return corpus[filters.fiscal_years[0]][:k]

    scorer = WordOverlap()
    reranked = R.RerankingRetriever(base, scorer, depth=20)
    f = Filters(tickers=("META",), fiscal_years=(2024, 2025))
    out = asyncio.run(search_per_entity(reranked.search, "meta headcount", 4, f))
    assert [r.hit.chunk_id for r in out] == [2, 4, 1, 3]  # each year's best first
    assert scorer.calls == [4]  # every entity's candidates in one rerank call
    assert [r.first_rank for r in out] == [2, 2, 1, 1]  # rank within its own entity
    assert [r.hit.chunk_id for r in interleave([out[:1], out], 3)] == [
        2,
        4,
        1,
    ]  # dedup on .hit


def test_bedrock_reranker_sends_cohere_body_and_realigns_scores():
    sent = {}

    class FakeBedrock:
        def invoke_model(self, **kw):
            sent.update(kw)
            body = {
                "results": [
                    {"index": 1, "relevance_score": 0.9},
                    {"index": 0, "relevance_score": 0.2},
                ]
            }
            return {"body": io.BytesIO(json.dumps(body).encode())}

    r = R.BedrockCohereReranker(client=FakeBedrock())
    scores = asyncio.run(r.score("q?", ["a", "b"]))
    assert scores == [0.2, 0.9]
    assert sent["modelId"] == "cohere.rerank-v3-5:0"
    assert json.loads(sent["body"]) == {
        "query": "q?",
        "documents": ["a", "b"],
        "top_n": 2,
        "api_version": 2,
    }


def test_cohere_reranker_realigns_scores():
    class FakeCohere:
        async def rerank(self, **kw):
            assert kw["top_n"] == 3 and kw["model"] == "rerank-v3.5"
            rs = [
                SimpleNamespace(index=2, relevance_score=0.8),
                SimpleNamespace(index=0, relevance_score=0.1),
            ]
            return SimpleNamespace(results=rs)

    scores = asyncio.run(
        R.CohereReranker(client=FakeCohere()).score("q", ["a", "b", "c"])
    )
    assert scores == [0.1, float("-inf"), 0.8]  # a missing index sorts last


def test_cross_encoder_runs_model_in_thread(monkeypatch):
    class FakeEncoder:
        def __init__(self, model, max_length, device):
            self.args = (model, max_length, device)

        def predict(self, pairs, batch_size, show_progress_bar):
            return [len(t) for _, t in pairs]

    import sys
    import types

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        types.SimpleNamespace(CrossEncoder=FakeEncoder),
    )
    ce = R.CrossEncoderReranker()
    assert asyncio.run(ce.score("q", ["ab", "abcd"])) == [2.0, 4.0]
    assert ce._encoder.args == ("BAAI/bge-reranker-v2-m3", 1024, None)


def test_get_reranker_specs(monkeypatch):
    monkeypatch.delenv("RAG_RERANKER", raising=False)
    assert R.get_reranker("none") is None
    local = R.get_reranker("local:BAAI/bge-reranker-v2-m3")
    assert (
        isinstance(local, R.CrossEncoderReranker) and local._encoder is None
    )  # lazy load
    monkeypatch.setenv("RAG_RERANKER", "none")
    assert R.get_reranker() is None
    with pytest.raises(ValueError, match="Unsupported Bedrock"):
        R.get_reranker("bedrock:amazon.rerank-v1:0")
    with pytest.raises(ValueError, match="Unknown reranker"):
        R.get_reranker("openai:whatever")


def _two_years():
    corpus = {
        2024: [
            hit(1, "meta headcount 2024 grew", year=2024),
            hit(2, "meta revenue", year=2024),
        ],
        2025: [hit(3, "meta capex", year=2025), hit(4, "meta other", year=2025)],
    }

    async def base(question, k, filters):
        return corpus[filters.fiscal_years[0]][:k]

    return base, Filters(tickers=("META",), fiscal_years=(2024, 2025))


def test_batched_rerank_keeps_each_entitys_slots():
    """2024's chunks all outscore 2025's, but 2025 still gets every other slot."""
    base, f = _two_years()
    scorer = WordOverlap()
    out = asyncio.run(
        search_per_entity(
            R.RerankingRetriever(base, scorer).search, "meta headcount 2024 grew", 4, f
        )
    )
    assert [r.hit.fiscal_year for r in out] == [2024, 2025, 2024, 2025]
    assert scorer.calls == [4]


def test_batched_and_per_entity_calls_give_the_same_hits():
    base, f = _two_years()
    q = "meta headcount 2024 grew"
    batched = asyncio.run(
        search_per_entity(R.RerankingRetriever(base, WordOverlap()).search, q, 3, f)
    )
    scorer = WordOverlap()
    unbatched = asyncio.run(
        search_per_entity(
            R.RerankingRetriever(base, scorer, batch_entities=False).search, q, 3, f
        )
    )
    assert scorer.calls == [2, 2]
    assert [(r.hit.chunk_id, r.score, r.first_rank) for r in batched] == [
        (r.hit.chunk_id, r.score, r.first_rank) for r in unbatched
    ]


def test_batched_rerank_with_no_candidates():
    async def base(question, k, filters):
        return []

    f = Filters(tickers=("META",), fiscal_years=(2024, 2025))
    scorer = WordOverlap()
    assert (
        asyncio.run(
            search_per_entity(R.RerankingRetriever(base, scorer).search, "q", 6, f)
        )
        == []
    )
    assert scorer.calls == []


def test_bedrock_reranker_counts_retries():
    class Throttled:
        def invoke_model(self, **kw):
            body = {"results": [{"index": 0, "relevance_score": 0.5}]}
            return {
                "body": io.BytesIO(json.dumps(body).encode()),
                "ResponseMetadata": {"RetryAttempts": 2},
            }

    rr = R.BedrockCohereReranker(client=Throttled())
    assert asyncio.run(rr.score("q", ["a"])) == [0.5]
    assert rr.retries == 2
