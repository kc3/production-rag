"""Check an answer's citations against the passages it was given.

Three checks, from hard to soft:
  - invalid: a marker like [7] when only 6 passages were shown. Stripped from the answer.
  - uncited: a sentence with a figure in it but no citation.
  - unverified_numbers: a figure in a cited sentence that appears in none of the
    passages it cites. Calculated figures (a growth rate the model worked out)
    land here too, so this is a warning to read, not proof of a hallucination.
A sentence that shows its arithmetic ("166,000 - 36,000 = 130,000"), as the prompt
asks for comparisons, needs no citation of its own: its inputs must appear in a
passage the answer cites, and its result is not checked.
An answer with no valid citation at all is not grounded; chain.py refuses it.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

CITE_RE = re.compile(r"\[(\d+(?:\s*(?:,|-|–)\s*\d+)*)\]")
NUMBER_RE = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?")
CALC_RE = re.compile(r"\d\s*(?:[a-z]+\s*)?[-−–+×*/÷]\s*\$?\d.*=\s*\$?\d")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z$\d\"'(])|\n+")


@dataclass(frozen=True)
class Validation:
    cited: list[int] = field(
        default_factory=list
    )  # valid passage numbers, in order of first use
    invalid: list[int] = field(default_factory=list)
    uncited: list[str] = field(
        default_factory=list
    )  # sentences with figures but no citation
    unverified_numbers: list[str] = field(default_factory=list)

    @property
    def grounded(self) -> bool:
        return bool(self.cited)

    @property
    def ok(self) -> bool:
        return self.grounded and not (
            self.invalid or self.uncited or self.unverified_numbers
        )


def cited_numbers(text: str) -> list[int]:
    """Passage numbers in [2], [1][3], [1, 3] and [2-4] markers."""
    out: list[int] = []
    for group in CITE_RE.findall(text):
        for part in group.split(","):
            span = re.fullmatch(r"\s*(\d+)\s*[-–]\s*(\d+)\s*", part)
            out.extend(range(int(span[1]), int(span[2]) + 1) if span else [int(part)])
    return out


def _norm_number(s: str) -> str:
    return s.replace("$", "").replace(",", "").rstrip("%").rstrip(".")


def _is_trivial(n: str) -> bool:
    """Years and small counts ("two segments", "Item 7") are not checked."""
    if "." in n:
        return False
    value = int(n)
    return value <= 10 or 1990 <= value <= 2035


def _numbers(text: str) -> list[str]:
    return [m for m in NUMBER_RE.findall(text) if not _is_trivial(_norm_number(m))]


def _passage_numbers(passage: str) -> set[str]:
    return {_norm_number(m) for m in NUMBER_RE.findall(passage)}


def validate(answer: str, passages: Sequence[str]) -> Validation:
    n = len(passages)
    sentences = [s.strip() for s in SENTENCE_RE.split(answer) if s.strip()]
    cited: list[int] = []
    invalid: list[int] = []
    for sentence in sentences:
        for m in cited_numbers(sentence):
            if 1 <= m <= n:
                cited += [m] if m not in cited else []
            elif m not in invalid:
                invalid.append(m)
    answer_known = set().union(
        set(), *(_passage_numbers(passages[m - 1]) for m in cited)
    )

    uncited: list[str] = []
    unverified: list[str] = []
    for sentence in sentences:
        good = [m for m in cited_numbers(sentence) if 1 <= m <= n]
        bare = CITE_RE.sub("", sentence)
        if not good and CALC_RE.search(bare):  # shown arithmetic: check the inputs only
            lhs, rhs = bare.rsplit("=", 1)
            results = {
                _norm_number(r) for r in _numbers(rhs)
            }  # restated results aren't inputs
            inputs = [f for f in _numbers(lhs) if _norm_number(f) not in results]
            unverified += [f for f in inputs if _norm_number(f) not in answer_known]
            continue
        figures = _numbers(bare)
        if figures and not good:
            uncited.append(sentence)
        elif good:
            known = set().union(*(_passage_numbers(passages[m - 1]) for m in good))
            unverified += [f for f in figures if _norm_number(f) not in known]
    return Validation(cited, invalid, uncited, unverified)


def strip_invalid(answer: str, n_passages: int) -> str:
    """Remove markers that point past the last passage; keep valid ones untouched."""

    def keep(m: re.Match[str]) -> str:
        nums = [x for x in cited_numbers(m[2]) if 1 <= x <= n_passages]
        return m[1] + "".join(f"[{x}]" for x in nums) if nums else ""

    return re.sub(r"(\s?)(" + CITE_RE.pattern + ")", keep, answer)
