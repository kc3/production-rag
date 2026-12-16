"""Tests for filter extraction and one-search-per-entity merging (offline)."""

import asyncio
import json
from pathlib import Path

import pytest

from rag_app.retrieval.filters import (
    extract_filters,
    extract_tickers,
    extract_years,
    split_entities,
)
from rag_app.retrieval.hybrid import FusedHit, interleave, search_per_entity
from rag_app.retrieval.vector import Filters, Hit

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize(
    ("question", "tickers"),
    [
        ("What was Microsoft Cloud revenue?", ("MSFT",)),
        ("By how much did AWS sales grow?", ("AMZN",)),
        ("How much did Google Cloud revenues increase?", ("GOOGL",)),
        ("What did JPMorganChase report?", ("JPM",)),
        ("Approximately how many employees does Johnson & Johnson have?", ("JNJ",)),
        ("Which had more employees, Apple or NVIDIA?", ("AAPL", "NVDA")),
        ("What was Meta's headcount?", ("META",)),
        ("how many associates does walmart have", ("WMT",)),  # long names: any case
    ],
)
def test_companies_from_names_products_and_tickers(question, tickers):
    assert extract_tickers(question) == tickers


@pytest.mark.parametrize(
    "question",
    [
        "Which filings carry metadata about apples and the paper chase?",  # common words, lowercase
        "How is the Apple Card portfolio performing?",  # names a product of another company
        "What were aws costs?",  # lowercase acronym is not a reliable signal
    ],
)
def test_no_false_companies(question):
    assert extract_tickers(question) == ()


@pytest.mark.parametrize(
    ("question", "years"),
    [
        ("revenue in fiscal year 2025", (2025,)),
        ("headcount at the end of 2025", (2025,)),
        ("employees as of June 30, 2025", (2025,)),
        ("growth in FY24", (2024,)),
        ("FY 2023 results", (2023,)),
        ("change from fiscal year 2023 to fiscal year 2025", (2023, 2024, 2025)),
        ("growth between 2024 and 2025", (2024, 2025)),
        ("the 2023-2025 trend", (2023, 2024, 2025)),
        ("growth in 2025 compared with 2024", (2024, 2025)),
        (
            "dividend for fiscal year 2027",
            (2027,),
        ),  # outside the corpus: kept, retrieves nothing
        ("What are Amazon's reportable segments?", ()),
        ("revenue of $57.0 billion, up 114%", ()),
    ],
)
def test_years(question, years):
    assert extract_years(question) == years


def test_extract_filters_leaves_unmentioned_fields_open():
    f = extract_filters("What are Amazon's reportable segments?")
    assert f == Filters(tickers=("AMZN",), fiscal_years=None)
    assert extract_filters("What is a 10-K?") == Filters()


def test_golden_set_extraction_has_no_wrong_companies_and_only_expected_year_gaps():
    gaps = []
    for line in (ROOT / "eval" / "dataset.jsonl").read_text().splitlines():
        row = json.loads(line)
        got = extract_filters(row["question"])
        label = row["ticker"] if isinstance(row["ticker"], list) else [row["ticker"]]
        assert got.tickers == tuple(sorted(label)), row["id"]
        want = row.get("fiscal_year")
        want = (
            None
            if want is None
            else tuple(sorted(want if isinstance(want, list) else [want]))
        )
        if got.fiscal_years != want:
            gaps.append(row["id"])
    # No year mentioned (no filter, by design): amzn-002, cvx-001, cvx-002, meta-003,
    # msft-004. A year outside the corpus (labelled None): msft-010, wmt-002.
    # Extra years that are correct by the rules: jnj-002 names 2024 as the comparison
    # year (answer is in the 2025 filing); aapl-006 says "from 2023 to 2025", a range.
    assert sorted(gaps) == [
        "aapl-006",
        "amzn-002",
        "cvx-001",
        "cvx-002",
        "jnj-002",
        "meta-003",
        "msft-004",
        "msft-010",
        "wmt-002",
    ]


def test_split_entities_only_for_two_to_four_pairs():
    assert split_entities(None) == []
    assert split_entities(Filters(tickers=("MSFT",), fiscal_years=(2025,))) == []
    pairs = split_entities(Filters(tickers=("AAPL", "NVDA"), fiscal_years=(2025,)))
    assert [(p.tickers, p.fiscal_years) for p in pairs] == [
        (("AAPL",), (2025,)),
        (("NVDA",), (2025,)),
    ]
    assert (
        len(split_entities(Filters(tickers=("MSFT",), fiscal_years=(2023, 2024, 2025))))
        == 3
    )
    assert (
        split_entities(
            Filters(tickers=("AAPL", "MSFT", "NVDA"), fiscal_years=(2024, 2025))
        )
        == []
    )  # 6 > 4


def h(cid: int, year: int = 2025) -> Hit:
    return Hit(cid, "META", year, "7", None, "t", 0.0)


def test_interleave_round_robins_and_dedups():
    a = [h(1), h(2), h(3)]
    b = [h(9), h(2), h(8)]
    assert [x.chunk_id for x in interleave([a, b], k=10)] == [1, 9, 2, 3, 8]
    fused = [FusedHit(h(5), 0.1, {"dense": 1}), FusedHit(h(6), 0.05, {"keyword": 1})]
    assert [
        x.hit.chunk_id for x in interleave([fused, [FusedHit(h(5), 0.2, {})]], k=1)
    ] == [5]


def test_search_per_entity_gives_every_year_a_top_slot():
    calls = []

    async def search(question, k, filters):
        calls.append(filters)
        year = filters.fiscal_years[0] if filters and filters.fiscal_years else 0
        base = 100 if year == 2024 else 200
        return [h(base + i, year) for i in range(k)]

    both = Filters(tickers=("META",), fiscal_years=(2024, 2025))
    hits = asyncio.run(search_per_entity(search, "q", 6, both))
    assert len(calls) == 2
    assert {x.fiscal_year for x in hits[:2]} == {2024, 2025}

    calls.clear()
    asyncio.run(
        search_per_entity(
            search, "q", 6, Filters(tickers=("META",), fiscal_years=(2025,))
        )
    )
    assert len(calls) == 1 and calls[0].fiscal_years == (2025,)
