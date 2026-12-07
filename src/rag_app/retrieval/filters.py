"""Filter extraction: which companies and fiscal years a question is about.

    >>> extract_filters("How did AWS sales growth in 2025 compare with 2024?")
    Filters(tickers=('AMZN',), fiscal_years=(2024, 2025), items=None)

Rules, not an LLM: every phrasing in the golden set (names, products, tickers,
"fiscal year 2025", "FY25", dates, "from 2023 to 2025") is regular enough to
match, and rules are free, instant, deterministic and unit-testable. Nothing
mentioned means no filter: a wrong filter hides the evidence, a missing one
only adds noise.

Years outside the corpus are kept on purpose: a question about fiscal 2028
then retrieves nothing, which is the right input for the abstain gate.

Known limitation: a calendar date maps to its calendar year, not the company's
fiscal year ("December 31, 2024" for Walmart should be FY2025). No golden
question hits this; the fix is a lookup against documents.period_end.
"""

from __future__ import annotations

import itertools
import re

from rag_app.retrieval.vector import Filters

MAX_ENTITIES = 4  # more (company, year) pairs than this: one combined search instead

# Aliases per ticker. Matching is case-insensitive except for names that are also
# everyday words or brands of something else, listed in CASE_SENSITIVE.
COMPANIES: dict[str, tuple[str, ...]] = {
    "AAPL": ("Apple", "iPhone", "iPad", "AAPL"),
    "MSFT": ("Microsoft", "Azure", "Xbox", "LinkedIn", "Activision", "MSFT"),
    "NVDA": ("NVIDIA", "NVDA"),
    "AMZN": ("Amazon", "Amazon Web Services", "AWS", "AMZN"),
    "GOOGL": ("Alphabet", "Google", "YouTube", "GOOGL", "GOOG"),
    "META": ("Meta", "Meta Platforms", "Facebook", "Instagram", "WhatsApp", "META"),
    "JPM": (
        "JPMorganChase",
        "JPMorgan Chase",
        "JPMorgan",
        "J.P. Morgan",
        "Chase",
        "JPM",
    ),
    "JNJ": ("Johnson & Johnson", "Johnson and Johnson", "J&J", "JNJ"),
    "CVX": ("Chevron", "CVX"),
    "WMT": ("Walmart", "Wal-Mart", "Sam's Club", "WMT"),
}
CASE_SENSITIVE = {"Apple", "Meta", "Chase", "AWS"} | {t for t in COMPANIES} | {"GOOG"}
# Phrases that contain an alias but name something else.
NOT_COMPANY = re.compile(r"\bApple Card\b|\bChase Bank\b", re.IGNORECASE)

_EDGE_L, _EDGE_R = r"(?<![A-Za-z0-9])", r"(?![A-Za-z0-9])"
_ALIASES = [
    (
        ticker,
        re.compile(
            _EDGE_L + re.escape(alias) + _EDGE_R,
            0 if alias in CASE_SENSITIVE else re.IGNORECASE,
        ),
    )
    for ticker, aliases in COMPANIES.items()
    for alias in aliases
]

_YEAR = r"(?:19|20)\d{2}"
_FY = r"(?:fiscal(?:\s+year)?\s+|FY\s?'?)?"
_RANGE = re.compile(
    rf"(?:from|between)\s+{_FY}({_YEAR})\s+(?:to|and|through|until)\s+{_FY}({_YEAR})"
    rf"|{_EDGE_L}({_YEAR})\s?[-–—]\s?({_YEAR}){_EDGE_R}",
    re.IGNORECASE,
)
_FY_SHORT = re.compile(r"\bFY\s?'?(\d{2})(?!\d)", re.IGNORECASE)
_YEAR_ANY = re.compile(rf"{_EDGE_L}({_YEAR}){_EDGE_R}")


def extract_tickers(question: str) -> tuple[str, ...]:
    text = NOT_COMPANY.sub(" ", question)
    found = {ticker for ticker, pattern in _ALIASES if pattern.search(text)}
    return tuple(sorted(found))


def extract_years(question: str) -> tuple[int, ...]:
    years: set[int] = set()
    rest = question
    for m in _RANGE.finditer(question):
        a, b = (int(g) for g in m.groups() if g)
        lo, hi = min(a, b), max(a, b)
        if hi - lo <= 10:
            years.update(range(lo, hi + 1))
        rest = rest.replace(m.group(0), " ")
    years.update(2000 + int(m.group(1)) for m in _FY_SHORT.finditer(rest))
    years.update(int(m.group(1)) for m in _YEAR_ANY.finditer(rest))
    return tuple(sorted(years))


def extract_filters(question: str) -> Filters:
    """Ticker and fiscal-year filters from the question; empty fields mean "no filter"."""
    return Filters(
        tickers=extract_tickers(question) or None,
        fiscal_years=extract_years(question) or None,
    )


def split_entities(
    filters: Filters | None, max_entities: int = MAX_ENTITIES
) -> list[Filters]:
    """One Filters per (company, year) pair, when there are 2 to max_entities of them.

    Returns [] when a single search is enough (one pair, or no filters) or when there
    are too many pairs to search separately.
    """
    if filters is None:
        return []
    tickers = filters.tickers or (None,)
    years = filters.fiscal_years or (None,)
    pairs = list(itertools.product(tickers, years))
    if not 2 <= len(pairs) <= max_entities:
        return []
    return [
        Filters(
            tickers=(t,) if t else None,
            fiscal_years=(y,) if y else None,
            items=filters.items,
        )
        for t, y in pairs
    ]
