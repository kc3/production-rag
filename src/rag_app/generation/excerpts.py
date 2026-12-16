"""Find the part of a cited passage that backs the answer, to show next to the citation.

A passage is ~800 tokens, too long to show whole. For each claim that cites it, this
picks the one sentence or table row that shares the most figures and words with the
claim. Nothing is generated: every excerpt is copied from the passage as it stands.
It shows where to look; it does not decide whether the claim is true.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from typing import Any

from rag_app.generation.citations import CITE_RE, SENTENCE_RE, cited_numbers

MAX_EXCERPTS = 2  # per passage
CONTEXT_CHARS = 240  # of the neighbouring sentence on each side

HEADER_RE = re.compile(r"^\S+ · FY\d{4} · [^\n]*\n+")
FIGURE_RE = re.compile(r"\d[\d,]*(?:\.\d+)?%?")
WORD_RE = re.compile(r"[a-z][a-z&'’-]+")
YEAR_RE = re.compile(r"(?:19|20)\d\d$")
_STOPWORDS = (
    "a an and are as at be been by for from had has have in into is it its more not of on "
    "or our over than that the their these this those to total up was we were which while "
    "with compared increase increased decrease decreased year years fiscal ended"
)
STOPWORDS = frozenset(_STOPWORDS.split())


def _figures(text: str) -> set[str]:
    """Without the percent sign, which tables often keep in a column of its own."""
    return {f.replace(",", "").rstrip("%") for f in FIGURE_RE.findall(text)}


def _words(text: str) -> set[str]:
    return {
        w.removesuffix("’s").removesuffix("'s").rstrip("s")
        for w in WORD_RE.findall(text.lower())
        if w not in STOPWORDS
    }


def _score(claim: str, text: str) -> float:
    """Shared figures count most, then shared words. Years only help to break ties:
    every passage of a filing is full of them."""
    shared = _figures(claim) & _figures(text)
    years = {f for f in shared if YEAR_RE.match(f)}
    claim_words, words = _words(claim), _words(text)
    overlap = len(claim_words & words)
    return (
        3.0 * len(shared - years)
        + 0.5 * len(years)
        + 2.0 * overlap / max(len(claim_words), 1)
        + 1.0 * overlap / max(len(words), 1)
    )


def claims_by_passage(answer: str) -> dict[int, list[str]]:
    """The words each marker stands behind: back to the previous marker, or to the start
    of the sentence. "Up 10% [1], while 2025 was up 6% [2]" gives 1 and 2 their own part."""
    claims: dict[int, list[str]] = {}
    for sentence in SENTENCE_RE.split(answer):
        start, claim = 0, ""
        for marker in CITE_RE.finditer(sentence):
            part = sentence[start : marker.start()]
            if WORD_RE.search(part.lower()) or FIGURE_RE.search(part):
                claim = part  # otherwise "[1][2]": the same words again
            start = marker.end()
            for n in cited_numbers(marker[0]):
                claims.setdefault(n, []).append(claim.strip(" ,;") or sentence)
    return claims


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _is_heading_row(cells: Sequence[str]) -> bool:
    """No figures other than years and dates: "Year Ended December 31," or "2023 | 2024"."""
    return not any(
        f for c in cells for f in _figures(c) if not YEAR_RE.match(f) and len(f) > 2
    )


def _align(cells: list[str]) -> list[str]:
    """Filings often leave the label column out of the heading row, which shifts it one
    column to the left of the figures. Push such a row back."""
    if cells and cells[0] and not cells[-1] and YEAR_RE.match(cells[0]):
        while not cells[-1]:
            cells = ["", *cells[:-1]]
    return cells


def _units(passage: str) -> Iterator[tuple[str, dict[str, Any], bool]]:
    """Every sentence and table row, as (text to compare, excerpt to show, whether it is a
    sentence that follows the unit before it in the same paragraph)."""
    lead_in = ""
    for block in HEADER_RE.sub("", passage).split("\n\n"):
        block = block.strip()
        if block.startswith("|"):
            rows = [_cells(r) for r in block.splitlines() if not set(r) <= set("|- ")]
            heading: list[list[str]] = []
            while rows and _is_heading_row(rows[0]):
                heading.append(_align(rows.pop(0)))
            for row in rows:
                if len([c for c in row if c]) > 1:
                    text = " ".join([lead_in, *heading[0], *row] if heading else row)
                    yield text, {"heading": heading[:2], "row": row}, False
            continue
        sentences = [s.strip() for s in SENTENCE_RE.split(block) if s.strip()]
        for i, sentence in enumerate(sentences):
            before = sentences[i - 1] if i else ""
            after = sentences[i + 1] if i + 1 < len(sentences) else ""
            yield (
                sentence,
                {
                    "before": _tail(before),
                    "quote": sentence.removeprefix("•").strip(),
                    "after": _head(after),
                },
                i > 0,
            )
        lead_in = block if len(block) < CONTEXT_CHARS else ""


def _head(text: str) -> str:
    if len(text) <= CONTEXT_CHARS:
        return text
    return text[:CONTEXT_CHARS].rsplit(" ", 1)[0] + " …"


def _tail(text: str) -> str:
    if len(text) <= CONTEXT_CHARS:
        return text
    return "… " + text[-CONTEXT_CHARS:].split(" ", 1)[-1]


def find_excerpts(passage: str, claims: Sequence[str]) -> list[dict[str, Any]]:
    """The best sentence or row for each claim, without repeats, in claim order.
    Sentences next to each other become one excerpt, or each would repeat the other."""
    units = list(_units(passage))
    picked: list[int] = []
    for claim in claims:
        if not units or len(picked) == MAX_EXCERPTS:
            break
        best = max(range(len(units)), key=lambda i: _score(claim, units[i][0]))
        if best not in picked:
            picked.append(best)
    out: list[dict[str, Any]] = []
    for i in picked:
        if i - 1 in picked and units[i][2]:
            continue  # shown with the sentence before it
        excerpt = units[i][1]
        while i + 1 in picked and units[i + 1][2]:
            i += 1
            following = units[i][1]
            quote = f"{excerpt['quote']} {following['quote']}"
            excerpt = {**excerpt, "quote": quote, "after": following["after"]}
        out.append(excerpt)
    return out


def add_excerpts(
    passages: Sequence[dict[str, Any]], contexts: Sequence[str], answer: str
) -> list[dict[str, Any]]:
    """Copies of the passages, with `excerpts` on those the answer cites."""
    claims = claims_by_passage(answer)
    return [
        {**p, "excerpts": find_excerpts(contexts[p["n"] - 1], claims[p["n"]])}
        if p["n"] in claims and p["n"] <= len(contexts)
        else dict(p)
        for p in passages
    ]
