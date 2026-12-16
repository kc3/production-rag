"""Ingest step 2: split each 10-K into section-aware chunks and store them in `chunks`.

    python -m rag_app.ingest.chunking --ticker MSFT       # chunk + store MSFT
    python -m rag_app.ingest.chunking                     # all filings in `documents`
    python -m rag_app.ingest.chunking --dry-run           # print stats, write nothing

How a filing becomes chunks
1. HTML -> blocks. Paragraph-like elements become text blocks. Tables with at least
   two rows of two or more cells become data tables (rendered as Markdown); layout
   tables (one-cell headings, as AMZN and WMT use) are treated as text.
2. Blocks -> Item sections (1, 1A, 7). Item headings are found by pattern; running
   page headers ("Item 1A" with no title, as in MSFT) and table-of-contents entries
   are discarded by keeping, for each Item, the occurrence followed by the most
   text. When Item 7 is only a cross-reference (CVX, JPM put MD&A elsewhere), the
   MD&A is located by its own heading and ends at the financial statements.
3. Sections -> chunks of about 800 tokens with about 100 tokens of overlap. Chunks
   never cross an Item boundary, start fresh at subheadings, and each table is its
   own chunk (split by rows, header repeated, if it is too long).
4. Every chunk starts with a header line, e.g.
   "MSFT · FY2025 · Item 1A Risk Factors · Issues in the development, deployment...",
   so retrieval can tell near-identical text from different companies and years apart.

Variants, each stored under its own chunker name so they can be compared side by side:

    --no-header    no header line                           (section-800-nohdr)
    --header v2    company name and fiscal year end, e.g.   (section-800-h2)
                   "Microsoft (MSFT) · fiscal year 2025, ended June 30, 2025 · Item 7 MD&A · ..."
    --context      an LLM-written sentence or two placing   (section-800-ctx)
                   the chunk in its section, after the header (rag_app.ingest.context)
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date
from functools import cache
from typing import Any, Protocol

CHUNKER = "section-800"
TARGET_TOKENS = 800
OVERLAP_TOKENS = 100
MIN_FLUSH_TOKENS = (
    150  # a subheading starts a new chunk only if the current one has this much
)
KEEP_ITEMS = {"1": "Business", "1A": "Risk Factors", "7": "MD&A"}

BLOCK_TAGS = {"p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6"}
BULLETS = {"•", "◦", "●", "▪", "■", "–", "-"}
ITEM_RE = re.compile(
    r"^\s*item\s*(1a|1b|1c|1|2|3|4|5|6|7a|7|8|9a|9b|9c|9|10|11|12|13|14|15|16)\b"
    r"[\s.:\-–—]*(.*)$",
    re.IGNORECASE,
)
MDA_RE = re.compile(r"^management.s discussion and analysis", re.IGNORECASE)
FIN_STATEMENTS_RE = re.compile(
    r"^(report of independent registered public accounting firm"
    r"|management.s report on internal control"
    r"|management.s responsibility for financial statements"
    r"|reports? of management\b"
    r"|quarterly results\b"
    r"|consolidated (statements?|balance sheets?)\b.*financial table of contents"
    r"|notes to (the )?consolidated financial statements)",
    re.IGNORECASE,
)
BOLD_RE = re.compile(r"font-weight\s*:\s*(bold|[6-9]00)", re.IGNORECASE)
ITALIC_RE = re.compile(r"font-style\s*:\s*italic", re.IGNORECASE)


# --- Tokenizer ---------------------------------------------------------------


class Tokenizer(Protocol):
    def encode(self, text: str) -> list[Any]: ...
    def decode(self, tokens: list[Any]) -> str: ...


@cache
def default_tokenizer() -> Tokenizer:
    import tiktoken

    return tiktoken.get_encoding("cl100k_base")


# --- 1. HTML -> blocks -------------------------------------------------------


@dataclass
class Block:
    kind: str  # "text" | "table"
    text: str
    emphasis: bool = False  # whole block bold or italic: a likely subheading
    rows: list[list[str]] = field(default_factory=list)
    lead: str | None = (
        None  # inline bold/italic title opening a paragraph (risk factors)
    )

    @property
    def is_heading(self) -> bool:
        if self.kind != "text" or len(self.text) >= 250:
            return False
        caps = (
            self.text.isupper() and len(self.text.split()) >= 2 and len(self.text) < 100
        )
        return self.emphasis or caps


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace(" ", " ")).strip()


def _styled(s: Any, el: Any) -> bool:
    for anc in s.parents:
        if anc is el.parent:
            return False
        style = anc.get("style", "") if hasattr(anc, "get") else ""
        if (
            anc.name in ("b", "strong", "i", "em")
            or BOLD_RE.search(style)
            or ITALIC_RE.search(style)
        ):
            return True
    return False


def _emphasis(el: Any) -> tuple[bool, str | None]:
    """(whole block bold/italic?, leading bold/italic run if only the start is styled)."""
    from bs4 import NavigableString

    total = styled = 0
    lead: list[str] = []
    in_lead = True
    for s in el.descendants:
        if not isinstance(s, NavigableString) or not s.strip():
            continue
        n = len(s.strip())
        total += n
        if _styled(s, el):
            styled += n
            if in_lead:
                lead.append(str(s))
        else:
            in_lead = False
    whole = total > 0 and styled / total >= 0.9
    lead_text = _clean("".join(lead))
    if whole or not (15 <= len(lead_text) < 300):
        return whole, None
    return False, lead_text.rstrip(" .")


def _table_rows(table: Any) -> list[list[str]]:
    rows = []
    for tr in table.find_all("tr"):
        cells = [_clean(td.get_text(" ")) for td in tr.find_all(["td", "th"])]
        merged: list[str] = []
        for c in cells:
            if not c or c in BULLETS:
                continue
            if merged and (c in {")", "%", ")%"} or merged[-1] in {"$", "("}):
                merged[-1] += c
            else:
                merged.append(c)
        if merged:
            rows.append(merged)
    return rows


def _markdown(rows: list[list[str]]) -> str:
    width = max(len(r) for r in rows)
    padded = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(padded[0]) + " |", "|" + " --- |" * width]
    lines += ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join(lines)


def html_to_blocks(html: bytes | str) -> list[Block]:
    from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

    warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
    soup = BeautifulSoup(html, "lxml")
    for tag in soup.find_all(["script", "style", "ix:header"]):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none", re.IGNORECASE)):
        tag.decompose()

    blocks: list[Block] = []
    root = soup.body or soup
    for el in root.find_all(True):
        if el.name == "table":
            if el.find_parent("table") is not None:
                continue
            rows = _table_rows(el)
            if sum(1 for r in rows if len(r) >= 2) >= 2:
                blocks.append(Block("table", _markdown(rows), rows=rows))
            else:  # layout table: headings and single-cell text
                whole, _ = _emphasis(el)
                for r in rows:
                    text = _clean(" ".join(r))
                    if text:
                        blocks.append(Block("text", text, whole))
            continue
        if el.name not in BLOCK_TAGS or el.find_parent("table") is not None:
            continue
        if el.find(list(BLOCK_TAGS | {"table"})) is not None:
            continue  # not a leaf block; its children are visited separately
        text = _clean(el.get_text(" "))
        if text:
            whole, lead = _emphasis(el)
            blocks.append(Block("text", text, whole, lead=lead))
    return blocks


PAGE_NOISE_RE = re.compile(
    r"^(\d{1,3}|page \d+|part i{1,3}v?|item \d{1,2}[a-c]?\.?|table of contents"
    r"|\d{1,3}\s.{0,80}form 10-k|.{0,80}form 10-k\s\d{1,3})$",  # page footers
    re.IGNORECASE,
)


def drop_page_noise(blocks: Sequence[Block]) -> list[Block]:
    """Remove page numbers, bare running headers and short text repeated on many pages."""
    from collections import Counter

    counts = Counter(b.text for b in blocks if b.kind == "text" and len(b.text) < 200)
    return [
        b
        for b in blocks
        if not (
            b.kind == "text"
            and (
                PAGE_NOISE_RE.match(b.text)
                or (len(b.text) < 200 and counts[b.text] >= 4)
            )
        )
    ]


# --- 2. Blocks -> Item sections ---------------------------------------------


@dataclass
class Section:
    item: str
    blocks: list[Block]


def _span_chars(blocks: Sequence[Block], start: int, end: int) -> int:
    return sum(len(b.text) for b in blocks[start:end])


def find_sections(
    blocks: Sequence[Block], keep: Iterable[str] = KEEP_ITEMS
) -> list[Section]:
    # Candidate Item headings: short text blocks like "Item 1A. Risk Factors" (title required,
    # which drops MSFT-style running headers that say only "Item 1A").
    cands: list[tuple[int, str]] = []
    for i, b in enumerate(blocks):
        if b.kind != "text" or len(b.text) >= 200:
            continue
        m = ITEM_RE.match(b.text)
        if m and len(m.group(2).strip()) >= 3:
            item = m.group(1).upper()
            if cands and cands[-1][1] == item:
                continue  # repeated heading for the same Item: keep the first
            cands.append((i, item))

    # For each Item keep the occurrence followed by the most text (drops the table of contents).
    best: dict[str, tuple[int, int]] = {}
    for n, (i, item) in enumerate(cands):
        end = cands[n + 1][0] if n + 1 < len(cands) else len(blocks)
        span = _span_chars(blocks, i, end)
        if span > best.get(item, (0, -1))[1]:
            best[item] = (i, span)

    starts = sorted((i, item) for item, (i, _) in best.items())
    sections = []
    for n, (i, item) in enumerate(starts):
        if item not in set(keep):
            continue
        end = starts[n + 1][0] if n + 1 < len(starts) else len(blocks)
        if item == "7" and _span_chars(blocks, i, end) < 2_000:
            mda = _locate_mda(blocks, after=i, cands=cands)
            if mda:
                i, end = mda
        sections.append(Section(item, list(blocks[i:end])))
    return sections


def _locate_mda(
    blocks: Sequence[Block], after: int, cands: Sequence[tuple[int, str]]
) -> tuple[int, int] | None:
    """Find MD&A placed outside Item 7 (Item 7 is just a cross-reference)."""
    headers = [
        i
        for i, b in enumerate(blocks)
        if i > after + 1 and len(b.text) < 400 and MDA_RE.match(b.text)
    ]
    if not headers:
        return None
    start, last = headers[0], headers[-1]
    for j in range(last + 1, len(blocks)):
        if len(blocks[j].text) < 400 and FIN_STATEMENTS_RE.match(blocks[j].text):
            return start, j
    later_items = [i for i, _ in cands if i > start]
    return start, (later_items[0] if later_items else len(blocks))


# --- 3. Sections -> chunks ---------------------------------------------------


@dataclass(frozen=True)
class ChunkRecord:
    item: str
    heading: str | None
    position: int
    text: str  # includes the header line
    token_count: int
    content_hash: str


def header_line_v2(
    ticker: str, fiscal_year: int, item: str, heading: str | None, period_end: date
) -> str:
    """Header v2: the company's name and when its fiscal year ended, as questions say them."""
    from rag_app.retrieval.filters import COMPANIES

    name = COMPANIES.get(ticker, (ticker,))[0]
    ended = f"{period_end:%B} {period_end.day}, {period_end.year}"
    parts = [
        f"{name} ({ticker})",
        f"fiscal year {fiscal_year}, ended {ended}",
        f"Item {item} {KEEP_ITEMS.get(item, '')}".strip(),
    ]
    if heading:
        parts.append(heading[:200])
    return " · ".join(parts)


def header_line(ticker: str, fiscal_year: int, item: str, heading: str | None) -> str:
    parts = [
        ticker,
        f"FY{fiscal_year}",
        f"Item {item} {KEEP_ITEMS.get(item, '')}".strip(),
    ]
    if heading:
        parts.append(heading[:200])
    return " · ".join(parts)


def _split_table(rows: list[list[str]], tok: Tokenizer, target: int) -> list[str]:
    header, body = rows[0], rows[1:]
    parts, current = [], [header]
    for row in body:
        candidate = current + [row]
        if len(current) > 1 and len(tok.encode(_markdown(candidate))) > target:
            parts.append(_markdown(current))
            current = [header, row]
        else:
            current = candidate
    parts.append(_markdown(current))
    return parts


def chunk_section(
    section: Section,
    ticker: str,
    fiscal_year: int,
    tok: Tokenizer | None = None,
    target: int = TARGET_TOKENS,
    overlap: int = OVERLAP_TOKENS,
    with_header: bool = True,
) -> list[tuple[str | None, str]]:
    """Return (heading, body) pairs for one section; the header line is added later."""
    tok = tok or default_tokenizer()
    out: list[tuple[str | None, str]] = []
    heading: str | None = None
    chunk_heading: str | None = None
    buf: list[Any] = []  # tokens of the chunk being built

    def flush(keep_tail: bool) -> None:
        nonlocal buf, chunk_heading
        if buf:
            out.append((chunk_heading, tok.decode(buf).strip()))
        buf = buf[-overlap:] if keep_tail and overlap else []
        chunk_heading = heading

    # The Item heading itself is carried by the header line.
    blocks = drop_page_noise(section.blocks[1:])
    for b in blocks:
        if b.lead and not b.is_heading:  # "Risk title. Body text..." in one paragraph
            if len(buf) >= MIN_FLUSH_TOKENS:
                flush(keep_tail=False)
            heading = b.lead
            if not buf:
                chunk_heading = heading
        if b.is_heading:
            if len(buf) >= MIN_FLUSH_TOKENS:
                flush(keep_tail=False)
            heading = b.text
            if not buf:
                chunk_heading = heading
            buf += tok.encode(("\n\n" if buf else "") + b.text)
            continue
        if b.kind == "table":
            lead_in = ""
            if (
                buf and len(buf) < MIN_FLUSH_TOKENS
            ):  # a heading or short intro: keep with the table
                lead_in = tok.decode(buf).strip() + "\n\n"
                buf = []
            else:
                flush(keep_tail=False)
            for n, part in enumerate(_split_table(b.rows, tok, target)):
                out.append(
                    (
                        chunk_heading if n == 0 and lead_in else heading,
                        (lead_in if n == 0 else "") + part,
                    )
                )
            chunk_heading = heading
            continue
        tokens = tok.encode(("\n\n" if buf else "") + b.text)
        if len(buf) + len(tokens) <= target:
            if not buf:
                chunk_heading = heading
            buf += tokens
            continue
        flush(keep_tail=True)
        tokens = tok.encode(("\n\n" if buf else "") + b.text)
        while len(buf) + len(tokens) > target:  # paragraph longer than a chunk
            room = target - len(buf)
            buf += tokens[:room]
            tokens = tokens[room:]
            flush(keep_tail=True)
        buf += tokens
    flush(keep_tail=False)
    return [(h, body) for h, body in out if body]


@dataclass(frozen=True)
class RawChunk:
    """A chunk before its header line: what the context step needs to see."""

    item: str
    heading: str | None
    body: str
    section: int  # index into the filing's section texts


def split_filing(
    html: bytes | str, ticker: str, fiscal_year: int, tok: Tokenizer | None = None
) -> tuple[list[RawChunk], list[str]]:
    """Chunks without headers, plus the full text of each Item section they came from."""
    tok = tok or default_tokenizer()
    raw: list[RawChunk] = []
    sections: list[str] = []
    for section in find_sections(html_to_blocks(html)):
        sections.append("\n\n".join(b.text for b in drop_page_noise(section.blocks)))
        for heading, body in chunk_section(section, ticker, fiscal_year, tok):
            raw.append(RawChunk(section.item, heading, body, len(sections) - 1))
    return raw, sections


def make_records(
    raw: Sequence[RawChunk],
    ticker: str,
    fiscal_year: int,
    tok: Tokenizer | None = None,
    header: str | None = "v1",
    period_end: date | None = None,
    contexts: Sequence[str] | None = None,
) -> list[ChunkRecord]:
    """Header line (v1, v2 or none), optional context, then the body."""
    tok = tok or default_tokenizer()
    if header == "v2" and period_end is None:
        raise ValueError("header v2 needs the filing's period_end")
    records: list[ChunkRecord] = []
    for n, r in enumerate(raw):
        parts = []
        if header == "v1":
            parts.append(header_line(ticker, fiscal_year, r.item, r.heading))
        elif header == "v2":
            assert period_end is not None
            parts.append(
                header_line_v2(ticker, fiscal_year, r.item, r.heading, period_end)
            )
        if contexts is not None and contexts[n]:
            parts.append(contexts[n])
        parts.append(r.body)
        text = "\n\n".join(parts)
        records.append(
            ChunkRecord(
                item=r.item,
                heading=r.heading,
                position=n,
                text=text,
                token_count=len(tok.encode(text)),
                content_hash=hashlib.sha256(text.encode()).hexdigest(),
            )
        )
    return records


def chunk_filing(
    html: bytes | str,
    ticker: str,
    fiscal_year: int,
    tok: Tokenizer | None = None,
    with_header: bool = True,
    header: str = "v1",
    period_end: date | None = None,
) -> list[ChunkRecord]:
    tok = tok or default_tokenizer()
    raw, _ = split_filing(html, ticker, fiscal_year, tok)
    return make_records(
        raw, ticker, fiscal_year, tok, header if with_header else None, period_end
    )


# --- 4. Store ----------------------------------------------------------------


def store_chunks(
    conn: Any,
    document_id: int,
    ticker: str,
    fiscal_year: int,
    chunker: str,
    chunks: Sequence[ChunkRecord],
) -> bool:
    """Replace a document's chunks for this chunker. Skips (returns False) if nothing changed."""
    existing = [
        r[0]
        for r in conn.execute(
            "SELECT content_hash FROM chunks WHERE document_id = %s AND chunker = %s ORDER BY position",
            (document_id, chunker),
        )
    ]
    if existing == [c.content_hash for c in chunks]:
        return False  # unchanged: keep rows, and their embeddings
    conn.execute(
        "DELETE FROM chunks WHERE document_id = %s AND chunker = %s",
        (document_id, chunker),
    )
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO chunks (document_id, chunker, ticker, fiscal_year, item, heading, position, "
            "text, token_count, content_hash) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            [
                (
                    document_id,
                    chunker,
                    ticker,
                    fiscal_year,
                    c.item,
                    c.heading,
                    c.position,
                    c.text,
                    c.token_count,
                    c.content_hash,
                )
                for c in chunks
            ],
        )
    return True


def main(argv: Sequence[str] | None = None) -> int:
    import os

    from rag_app.ingest.edgar import DEFAULT_STORE, connect, store_from_uri

    ap = argparse.ArgumentParser(prog="rag_app.ingest.chunking")
    ap.add_argument(
        "--ticker", action="append", help="Limit to these tickers (repeatable)"
    )
    ap.add_argument("--chunker", default=CHUNKER)
    ap.add_argument(
        "--no-header", action="store_true", help="Omit header lines (ablation)"
    )
    ap.add_argument(
        "--header",
        choices=["v1", "v2"],
        default="v1",
        help="v2 names the company and the fiscal year end (chunker suffix -h2)",
    )
    ap.add_argument(
        "--context",
        action="store_true",
        help="Prepend LLM-written context to each chunk (chunker suffix -ctx); "
        "see rag_app.ingest.context",
    )
    ap.add_argument("--dry-run", action="store_true", help="Print stats; write nothing")
    args = ap.parse_args(argv)
    if args.no_header and (args.header != "v1" or args.context):
        ap.error("--no-header cannot be combined with --header v2 or --context")
    suffix = "-nohdr" if args.no_header else "-h2" if args.header == "v2" else ""
    suffix += "-ctx" if args.context else ""
    chunker = args.chunker if args.chunker.endswith(suffix) else args.chunker + suffix
    contextualizer = None
    estimated = None
    if args.context and not args.dry_run:
        from rag_app.ingest.context import Contextualizer

        contextualizer = Contextualizer()
    elif args.context:
        from rag_app.ingest.context import Usage, estimate

        estimated = Usage()

    store = store_from_uri(os.environ.get("RAG_RAW_STORE", DEFAULT_STORE))
    conn = connect()
    try:
        docs = conn.execute(
            "SELECT id, ticker, fiscal_year, period_end FROM documents "
            "ORDER BY ticker, fiscal_year"
        ).fetchall()
        wanted = {t.upper() for t in args.ticker} if args.ticker else None
        docs = [d for d in docs if not wanted or d[1] in wanted]
        if not docs:
            raise SystemExit(
                "No matching documents. Run `python -m rag_app.ingest.edgar` first."
            )

        changed = 0
        for doc_id, ticker, year, period_end in docs:
            html = store.read(f"{ticker}/{year}/10-K.htm")
            if html is None:
                print(
                    f"{ticker} FY{year}: raw filing missing from store", file=sys.stderr
                )
                continue
            raw, sections = split_filing(html, ticker, year)
            if estimated is not None:
                e = estimate(raw, sections)
                for f in ("calls", "input", "cache_write", "cache_read", "output"):
                    setattr(estimated, f, getattr(estimated, f) + getattr(e, f))
            contexts = (
                contextualizer.run(ticker, year, raw, sections)
                if contextualizer
                else None
            )
            chunks = make_records(
                raw,
                ticker,
                year,
                header=None if args.no_header else args.header,
                period_end=period_end,
                contexts=contexts,
            )
            by_item = {i: sum(1 for c in chunks if c.item == i) for i in KEEP_ITEMS}
            tokens = sum(c.token_count for c in chunks)
            missing = [i for i, n in by_item.items() if n == 0]
            note = f"  MISSING Item {', '.join(missing)}" if missing else ""
            print(
                f"{ticker} FY{year}: {len(chunks)} chunks, {tokens:,} tokens {by_item}{note}"
            )
            if not args.dry_run and store_chunks(
                conn, doc_id, ticker, year, chunker, chunks
            ):
                changed += 1
        if not args.dry_run:
            if changed:
                conn.execute("TRUNCATE answer_cache")
            conn.commit()
            print(f"{changed} document(s) re-chunked under chunker '{chunker}'")
        if contextualizer:
            print(contextualizer.summary())
        if estimated is not None:
            print(
                f"Context estimate: {estimated.calls} calls, ~{estimated.cache_read:,} "
                f"cache-read tokens, ~${estimated.cost():.2f}"
            )
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
