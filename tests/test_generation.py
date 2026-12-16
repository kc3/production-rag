"""Offline tests for generation: prompt, citation checks, abstain gate, chat providers."""

import asyncio
from types import SimpleNamespace

import pytest

from rag_app.generation import chain as C
from rag_app.generation.citations import cited_numbers, strip_invalid, validate
from rag_app.generation.prompts import NOT_FOUND, format_passages
from rag_app.providers import llm as L
from rag_app.providers.llm import Completion
from rag_app.retrieval.rerank import RerankedHit
from rag_app.retrieval.vector import Hit

PASSAGES = [
    "MSFT · FY2025 · Item 1 · Human capital\n\nwe employed approximately 228,000 people on a full-time basis",
    "MSFT · FY2025 · Item 7 · Overview\n\nAzure and other cloud services revenue grew 39%",
]


def hit(cid, text, ticker="MSFT", year=2025):
    return Hit(cid, ticker, year, "7", "Overview", text, 0.0)


# --- Citations --------------------------------------------------------------------------


def test_markers_parse_every_style():
    assert cited_numbers("a [1][3] b [2-4] c [1, 6] d [2–3]") == [
        1,
        3,
        2,
        3,
        4,
        1,
        6,
        2,
        3,
    ]


def test_validate_grounded_answer_is_ok():
    v = validate(
        "Microsoft employed about 228,000 people in fiscal 2025 [1]. Azure grew 39% [2].",
        PASSAGES,
    )
    assert v.ok and v.cited == [1, 2]


def test_validate_flags_invalid_uncited_and_unverified():
    v = validate("Azure grew 41% [2]. Headcount was 228,000. See also [7].", PASSAGES)
    assert v.invalid == [7]
    assert v.uncited == ["Headcount was 228,000."]
    assert v.unverified_numbers == ["41%"]
    assert v.grounded and not v.ok


def test_validate_ignores_years_and_small_counts():
    v = validate("In fiscal year 2025 Microsoft reported 3 segments [1].", PASSAGES)
    assert v.ok


def test_number_must_be_in_a_cited_passage_not_any_passage():
    assert validate("Azure grew 39% [1].", PASSAGES).unverified_numbers == ["39%"]


def test_shown_calculation_needs_no_citation_but_inputs_are_checked():
    passages = [
        "Apple had approximately 166,000 employees",
        "NVIDIA had approximately 36,000 employees",
    ]
    ok = "Apple had 166,000 [1] and NVIDIA 36,000 [2]. Apple had 130,000 more (166,000 - 36,000 = 130,000)."
    assert validate(ok, passages).ok
    made_up = "Apple had 166,000 [1]. The gap is 130,000 (166,000 - 35,000 = 131,000)."
    v = validate(made_up, passages)
    assert v.uncited == [] and v.unverified_numbers == [
        "130,000",
        "35,000",
    ]  # neither is grounded
    dollars = "Cloud grew $15.5 billion [1]. That is $5.4 billion more ($15.5 billion - $10.1 billion = $5.4 billion)."
    assert validate(
        dollars, ["increased $15.5 billion", "increased $10.1 billion"]
    ).unverified_numbers == ["$10.1"]


def test_answer_without_citations_is_not_grounded():
    assert not validate("Microsoft is a large company.", PASSAGES).grounded


def test_strip_invalid_keeps_valid_markers():
    assert (
        strip_invalid("Rev grew [1][9]. Bad [8]. Ok [2, 7].", 6)
        == "Rev grew [1]. Bad. Ok [2]."
    )


# --- Prompt -----------------------------------------------------------------------------


def test_passages_are_numbered_tagged_and_escaped():
    text = format_passages([hit(1, "R&D <b>up</b>"), hit(2, "x", "META", 2024)])
    assert (
        '<passage id="1" company="MSFT" fiscal_year="2025" item="7">\nR&amp;D &lt;b&gt;up&lt;/b&gt;'
        in text
    )
    assert '<passage id="2" company="META" fiscal_year="2024"' in text


# --- Pipeline and abstain gate -----------------------------------------------------------


class FakeLLM:
    model = "fake"

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    async def complete(self, system, user, max_tokens=1024):
        self.calls.append(user)
        return Completion(self.reply, 100, 20, "end_turn")


def searcher(results):
    async def search(question, k, filters):
        return results[:k]

    return search


def reranked(score, text=PASSAGES[0]):
    return RerankedHit(hit(1, text), score, 1)


def run(pipe, q="How many people did Microsoft employ in fiscal 2025?"):
    return asyncio.run(pipe.answer(q))


def test_no_passages_refuses_without_llm_call():
    llm = FakeLLM("anything [1]")
    ans = run(
        C.RagPipeline(searcher([]), llm),
        "What dividend will Microsoft pay in fiscal year 2027?",
    )
    assert (ans.text, ans.refused, ans.reason) == (NOT_FOUND, True, "no_passages")
    assert llm.calls == [] and ans.filters["fiscal_years"] == (2027,)


def test_low_reranker_score_refuses_without_llm_call():
    llm = FakeLLM("anything [1]")
    ans = run(C.RagPipeline(searcher([reranked(0.02)]), llm, min_score=0.1))
    assert ans.reason == "low_score" and llm.calls == []


def test_gate_off_without_threshold_or_reranker_scores():
    ans = run(
        C.RagPipeline(
            searcher([hit(1, PASSAGES[0])]),
            FakeLLM("About 228,000 people [1]."),
            min_score=0.5,
        )
    )
    assert not ans.refused and ans.passages[0].score is None


def test_model_refusal_is_normalised():
    ans = run(
        C.RagPipeline(
            searcher([reranked(0.9)]),
            FakeLLM(f"{NOT_FOUND} The filing gives only a total."),
        )
    )
    assert (ans.text, ans.reason) == (NOT_FOUND, "model")


def test_uncited_answer_is_refused():
    ans = run(
        C.RagPipeline(
            searcher([reranked(0.9)]), FakeLLM("Microsoft has many employees.")
        )
    )
    assert (ans.text, ans.reason) == (NOT_FOUND, "uncited")


def test_answer_is_cited_and_invalid_markers_stripped():
    llm = FakeLLM("Microsoft employed approximately 228,000 people [1][4].")
    ans = run(C.RagPipeline(searcher([reranked(0.9)]), llm, min_score=0.1))
    assert not ans.refused and ans.reason is None
    assert ans.text == "Microsoft employed approximately 228,000 people [1]."
    assert ans.cited == [1] and ans.validation.invalid == [4]
    assert ans.passages[0].score == 0.9 and ans.usage == {
        "input_tokens": 100,
        "output_tokens": 20,
    }
    assert '<passage id="1" company="MSFT"' in llm.calls[0]
    assert set(ans.timings_ms) == {"retrieve", "generate"}
    assert ans.to_dict()["validation"]["ok"] is False


def test_multi_entity_question_searches_each_year():
    seen = []

    async def search(question, k, filters):
        seen.append(filters.fiscal_years)
        y = filters.fiscal_years[0]
        return [hit(y, f"headcount {y}", "META", y)]

    pipe = C.RagPipeline(search, FakeLLM("Headcount rose [1][2]."))
    ans = run(pipe, "How did Meta's headcount change between 2024 and 2025?")
    assert seen == [(2024,), (2025,)]
    assert [(p.ticker, p.fiscal_year) for p in ans.passages] == [
        ("META", 2024),
        ("META", 2025),
    ]


# --- Chat providers ------------------------------------------------------------------------


def test_bedrock_chat_uses_converse():
    sent = {}

    class FakeBedrock:
        def converse(self, **kw):
            sent.update(kw)
            return {
                "output": {"message": {"content": [{"text": " Answer [1]. "}]}},
                "usage": {"inputTokens": 50, "outputTokens": 5},
                "stopReason": "end_turn",
            }

    c = asyncio.run(
        L.BedrockChat("m", client=FakeBedrock()).complete("sys", "user", 300)
    )
    assert c == Completion("Answer [1].", 50, 5, "end_turn")
    assert sent["system"] == [{"text": "sys"}] and sent["inferenceConfig"] == {
        "maxTokens": 300,
        "temperature": 0,
    }


def test_openai_compatible_chat():
    class FakeCompletions:
        async def create(self, **kw):
            assert kw["messages"][0] == {"role": "system", "content": "sys"}
            msg = SimpleNamespace(content="Hi [1]")
            usage = SimpleNamespace(prompt_tokens=7, completion_tokens=2)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                usage=usage,
            )

    client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    c = asyncio.run(L.OpenAICompatibleChat("qwen", client=client).complete("sys", "u"))
    assert c == Completion("Hi [1]", 7, 2, "stop")


def test_get_chat_model_specs(monkeypatch):
    monkeypatch.delenv("RAG_LLM", raising=False)
    monkeypatch.setenv(
        "RAG_CHAT_MODEL", "global.anthropic.claude-haiku-4-5-20251001-v1:0"
    )
    monkeypatch.setattr(L, "BedrockChat", lambda model: SimpleNamespace(model=model))
    assert L.get_chat_model().model == "global.anthropic.claude-haiku-4-5-20251001-v1:0"
    monkeypatch.setattr(
        L,
        "OpenAICompatibleChat",
        lambda model, **kw: SimpleNamespace(model=model, **kw),
    )
    m = L.get_chat_model("ollama:qwen2.5:7b")
    assert m.model == "qwen2.5:7b" and m.api_key == "ollama"
    with pytest.raises(ValueError):
        L.get_chat_model("gemini:pro")
    with pytest.raises(ValueError):
        L.get_chat_model("bedrock")


def collect(agen):
    async def go():
        return [x async for x in agen]

    return asyncio.run(go())


def test_bedrock_chat_streams_deltas_then_completion():
    class FakeBedrock:
        def converse_stream(self, **kw):
            return {
                "stream": [
                    {"messageStart": {"role": "assistant"}},
                    {"contentBlockDelta": {"delta": {"text": "Hello "}}},
                    {"contentBlockDelta": {"delta": {"text": "[1]."}}},
                    {"messageStop": {"stopReason": "end_turn"}},
                    {"metadata": {"usage": {"inputTokens": 9, "outputTokens": 3}}},
                ]
            }

    out = collect(L.BedrockChat("m", client=FakeBedrock()).stream("s", "u"))
    assert out == ["Hello ", "[1].", Completion("Hello [1].", 9, 3, "end_turn")]


def test_bedrock_stream_reraises_errors():
    class Broken:
        def converse_stream(self, **kw):
            raise RuntimeError("throttled")

    with pytest.raises(RuntimeError, match="throttled"):
        collect(L.BedrockChat("m", client=Broken()).stream("s", "u"))


def test_openai_compatible_stream():
    def chunk(text=None, finish=None, usage=None):
        choices = (
            []
            if text is None and finish is None
            else [
                SimpleNamespace(
                    delta=SimpleNamespace(content=text), finish_reason=finish
                )
            ]
        )
        return SimpleNamespace(choices=choices, usage=usage)

    class FakeCompletions:
        async def create(self, **kw):
            assert kw["stream"] is True

            async def gen():
                for c in [
                    chunk("Hi "),
                    chunk("[1]", "stop"),
                    chunk(usage=SimpleNamespace(prompt_tokens=4, completion_tokens=2)),
                ]:
                    yield c

            return gen()

    client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    out = collect(L.OpenAICompatibleChat("q", client=client).stream("s", "u"))
    assert out == ["Hi ", "[1]", Completion("Hi [1]", 4, 2, "stop")]


def test_pipeline_stream_falls_back_to_complete():
    pipe = C.RagPipeline(
        searcher([reranked(0.9)]),
        FakeLLM("Microsoft employed approximately 228,000 people [1]."),
    )
    events = collect(
        pipe.stream("How many people did Microsoft employ in fiscal 2025?")
    )
    assert [e for e, _ in events] == ["sources", "delta", "done"]
    assert events[-1][1].cited == [1]
