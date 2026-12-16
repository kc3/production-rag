"""Offline tests for eval/run_ragas.py: pipeline and Ragas judge are stubbed."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "run_ragas", ROOT / "eval" / "run_ragas.py"
)
run_ragas = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_ragas)

ROWS = [
    {"id": "a", "type": "single_fact", "question": "Q1?", "ground_truth": "A1"},
    {
        "id": "b",
        "type": "unanswerable",
        "question": "Q2?",
        "ground_truth": "Not found in the filings.",
    },
    {
        "id": "c",
        "type": "unanswerable",
        "question": "Q3?",
        "ground_truth": "Not found in the filings.",
    },
]


def test_main_scores_answerable_with_ragas_and_unanswerable_by_refusal(
    tmp_path, monkeypatch
):
    dataset = tmp_path / "d.jsonl"
    dataset.write_text("\n".join(json.dumps(r) for r in ROWS))
    out = tmp_path / "results.json"

    answers = ["A1 [1]", "Not found in the filings.", "Some guess [2]"]
    monkeypatch.setattr(
        run_ragas,
        "run_pipeline",
        lambda qs, pipeline="naive": [
            {"answer": a, "contexts": ["ctx"], "sources": []} for a in answers
        ],
    )
    seen = {}

    def fake_ragas(rows, results):
        seen["ids"] = [r["id"] for r in rows]
        return {"faithfulness": 0.9, "context_recall": 0.5}, [{"faithfulness": 0.9}]

    monkeypatch.setattr(run_ragas, "ragas_scores", fake_ragas)
    monkeypatch.setattr(
        sys, "argv", ["x", "--dataset", str(dataset), "--out", str(out)]
    )

    assert run_ragas.main() == 0
    assert seen["ids"] == ["a"]  # judge only sees answerable rows
    assert json.loads(out.read_text()) == {
        "faithfulness": 0.9,
        "context_recall": 0.5,
        "refusal_accuracy": 0.5,
        "answer_rate": 1.0,
    }
    detail = [
        json.loads(line)
        for line in out.with_suffix(".detail.jsonl").read_text().splitlines()
    ]
    assert [d["refused"] for d in detail] == [False, True, False]
    assert detail[0]["scores"] == {"faithfulness": 0.9}


def test_placeholder_rows_give_stub_scores(tmp_path, monkeypatch):
    dataset = tmp_path / "d.jsonl"
    dataset.write_text('{"question": "...", "ground_truth": "..."}\n')
    out = tmp_path / "results.json"
    monkeypatch.setattr(
        sys, "argv", ["x", "--dataset", str(dataset), "--out", str(out)]
    )
    assert run_ragas.main() == 0
    assert json.loads(out.read_text()) == run_ragas.PLACEHOLDER_SCORES


def test_by_type_means_per_question_type_and_skips_failed_scores():
    rows = [
        {"type": "single_fact"},
        {"type": "cross_year"},
        {"type": "single_fact"},
        {"type": "unanswerable"},
    ]
    per_row = {
        0: {"answer_correctness": 1.0, "faithfulness": 1.0},
        1: {"answer_correctness": 0.5, "faithfulness": None},
        2: {"answer_correctness": 0.0, "faithfulness": 0.5},
    }
    out = run_ragas.by_type(rows, per_row)
    assert out["single_fact"] == {
        "n": 2,
        "answer_correctness": 0.5,
        "faithfulness": 0.75,
    }
    assert out["cross_year"] == {"n": 1, "answer_correctness": 0.5}
    assert "unanswerable" not in out


@pytest.mark.parametrize(
    ("fact", "answer", "ok"),
    [
        (
            "142%",
            "Data Center revenue grew 162%",
            False,
        ),  # nvda-003: wrong line of the passage
        ("142%", "up 142% from a year ago", True),
        (
            "$58.5 billion",
            "net income was $58.471 billion",
            True,
        ),  # within the fact's rounding
        ("$1.5 billion", "a decline of $1.423 billion", False),
        ("$19.19 billion", "an operating loss of $19,193 million", True),
        ("2.9%", "2.9 million associates", False),  # same digits, different kind
        ("7%", "grew 17%", False),
        ("~37,000", "about 37,180 more employees", True),
        ("July 2025", "completed in july 2025 [1]", True),
        ("138,200 | 140,800", "approximately 140,800 employees", True),
    ],
)
def test_fact_present(fact, answer, ok):
    assert run_ragas.fact_present(fact, answer) is ok


def test_key_fact_scores_skips_unanswerable_and_reports_misses():
    rows = [
        {"type": "single_fact", "key_facts": ["142%", "Hopper"]},
        {"type": "single_fact", "key_facts": ["34%"]},
        {"type": "unanswerable"},
    ]
    results = [
        {"answer": "Grew 162%, driven by Hopper [1]."},
        {"answer": "Grew 34% [1]."},
        {"answer": "Not found in the filings."},
    ]
    scores, missing = run_ragas.key_fact_scores(rows, results)
    assert scores == {"key_facts": 0.5}
    assert missing == {0: ["142%"], 1: []}


def test_every_answerable_golden_row_has_key_facts():
    for line in (ROOT / "eval" / "dataset.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["type"] != "unanswerable":
            assert row.get("key_facts"), row["id"]


def test_answer_rate_counts_refused_answerable_questions():
    rows = [{"type": "single_fact"}, {"type": "cross_year"}, {"type": "unanswerable"}]
    results = [{"answer": "A [1]"}, {"answer": "Not found in the filings."}] * 1 + [
        {"answer": "Not found in the filings."}
    ]
    scores, refused = run_ragas.refusal_scores(rows, results)
    assert scores == {"refusal_accuracy": 1.0, "answer_rate": 0.5}
    assert refused == [False, True, True]
