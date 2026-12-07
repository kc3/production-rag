"""Offline tests for eval/run_ragas.py: pipeline and Ragas judge are stubbed."""

import importlib.util
import json
import sys
from pathlib import Path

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
