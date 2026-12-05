"""Offline tests for eval/retrieval_metrics.py scoring."""

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "retrieval_metrics", ROOT / "eval" / "retrieval_metrics.py"
)
M = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = M  # dataclasses look their module up here
spec.loader.exec_module(M)

EV = {
    "ticker": "MSFT",
    "fiscal_year": 2025,
    "quote": "Azure and other cloud services revenue grew 34%",
}


def chunk(text, ticker="MSFT", year=2025):
    return M.Retrieved(ticker, year, text)


def test_match_needs_quote_company_and_year():
    text = (
        "Header\n\nAzure and other cloud  services\nrevenue grew 34% driven by demand."
    )
    assert M.matches(chunk(text), EV)  # whitespace-insensitive
    assert not M.matches(chunk(text, year=2024), EV)
    assert not M.matches(chunk(text, ticker="AMZN"), EV)
    assert not M.matches(chunk("Azure grew"), EV)


def test_score_row_rank_hit_and_reciprocal_rank():
    hits = [chunk("noise")] * 3 + [
        chunk("Azure and other cloud services revenue grew 34%")
    ]
    s = M.score_row(hits, [EV])
    assert s == {"rank": 4, "hit": True, "rr": 0.25, "evidence_recall": 1.0}
    late = [chunk("noise")] * 7 + [
        chunk("Azure and other cloud services revenue grew 34%")
    ]
    assert (
        M.score_row(late, [EV])["hit"] is False
        and M.score_row(late, [EV])["rr"] == 1 / 8
    )
    assert M.score_row([chunk("noise")] * 20, [EV]) == {
        "rank": None,
        "hit": False,
        "rr": 0.0,
        "evidence_recall": 0.0,
    }


def test_evidence_recall_for_multi_quote_rows():
    ev24 = {"ticker": "MSFT", "fiscal_year": 2024, "quote": "grew 30%"}
    hits = [
        chunk("Azure and other cloud services revenue grew 34%"),
        chunk("noise", year=2024),
    ]
    s = M.score_row(hits, [EV, ev24])
    assert s["rank"] == 1 and s["evidence_recall"] == 0.5


def test_aggregate_overall_and_by_type():
    scored = [
        {"type": "single_fact", "hit": True, "rr": 1.0, "evidence_recall": 1.0},
        {"type": "single_fact", "hit": False, "rr": 0.0, "evidence_recall": 0.0},
        {"type": "cross_year", "hit": True, "rr": 0.5, "evidence_recall": 0.5},
    ]
    m = M.aggregate(scored)
    assert m["n"] == 3 and m["hit@6"] == round(2 / 3, 4) and m["mrr@20"] == 0.5
    assert m["by_type"]["single_fact"]["hit@6"] == 0.5
    assert m["by_type"]["cross_year"]["evidence_recall@6"] == 0.5


def test_load_rows_skips_unanswerable(tmp_path):
    path = tmp_path / "d.jsonl"
    rows = [
        {
            "id": "a",
            "type": "single_fact",
            "question": "q",
            "ground_truth": "a",
            "evidence": [EV],
        },
        {
            "id": "b",
            "type": "unanswerable",
            "question": "q",
            "ground_truth": "x",
            "evidence": [],
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    assert [r["id"] for r in M.load_rows(path)] == ["a"]
