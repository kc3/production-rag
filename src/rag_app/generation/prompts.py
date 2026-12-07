"""The answer prompt: numbered passages in, a cited answer or an exact refusal out."""

from __future__ import annotations

from collections.abc import Sequence
from html import escape

from rag_app.retrieval.vector import Hit

NOT_FOUND = (
    "Not found in the filings."  # eval/run_ragas.py scores refusals by exact match
)

SYSTEM_PROMPT = f"""You answer questions about companies' SEC 10-K filings. You are given numbered passages from the filings, inside <passage> tags, and a question.

Rules:
1. Use only facts stated in the passages. Never use outside knowledge, even if you are sure of it.
2. End every sentence that states a fact with the number of the passage it comes from, like [2]. Use [1][3] when a sentence draws on two passages.
3. Copy figures exactly as the passage writes them, with their units ("$245.1 billion", "228,000", "16%"). Say which company and fiscal year each figure belongs to.
4. For comparisons across years or companies, give each figure with its own citation, then the comparison. If you calculate a difference or a growth rate, show the calculation.
5. If the passages do not contain the specific fact or figure the question asks for, reply with exactly this sentence and nothing else: {NOT_FOUND}
   Do not offer related figures instead (a company-wide total when a country was asked for, another year, a forecast the filing does not make).
6. Answer in a few sentences of plain prose. No headings, no preamble, no closing summary."""


def format_passages(hits: Sequence[Hit]) -> str:
    """Passages numbered from 1, with their company, year and section as attributes."""
    return "\n".join(
        f'<passage id="{n}" company="{h.ticker}" fiscal_year="{h.fiscal_year}" item="{h.item or ""}">\n'
        f"{escape(h.text, quote=False)}\n</passage>"
        for n, h in enumerate(hits, 1)
    )


def user_message(question: str, hits: Sequence[Hit]) -> str:
    return f"{format_passages(hits)}\n\nQuestion: {question}"
