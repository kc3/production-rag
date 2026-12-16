"""Tests for rag_app.ingest.chunking. Offline except the last test (needs TEST_DATABASE_URL)."""

import os
import re

import pytest

from rag_app.ingest import chunking as C


class WordTok:
    """Reversible stand-in for tiktoken: one token per word (whitespace kept)."""

    def encode(self, text):
        return re.findall(r"\s*\S+|\s+$", text)

    def decode(self, tokens):
        return "".join(tokens)


TOK = WordTok()
LOREM = " ".join(f"word{i}" for i in range(300))


def filing_html(item7_body: str = f"<p>{LOREM}</p>") -> str:
    return f"""<html><body>
    <div style="display:none"><ix:header>dei:EntityCentralIndexKey 0000789019</ix:header></div>
    <table><tr><td>Item 1. Business</td><td>3</td></tr><tr><td>Item 1A. Risk Factors</td><td>9</td></tr></table>
    <p>Item 1. Business</p>
    <p style="font-weight:700">Our Company</p>
    <p>{LOREM}</p>
    <p>12</p><p>PART I</p><p>Item 1</p>
    <p>HUMAN CAPITAL RESOURCES</p>
    <p>As of June 30, 2025, we employed approximately 228,000 people.</p>
    <table><tr><td>Item 1A. Risk Factors</td></tr></table>
    <p><span style="font-style:italic">Issues in the use of AI may result in harm.</span> We build AI. {LOREM}</p>
    <p>Item 2. Properties</p><p>We own buildings.</p>
    <p>Item 7. Management's Discussion and Analysis</p>
    {item7_body}
    <p style="font-weight:700">Key Financial Results</p>
    <table><tr><td>Metric</td><td>2025</td><td>2024</td></tr>
           <tr><td>Revenue</td><td>$</td><td>281,724</td><td>245,122</td></tr>
           <tr><td>Margin</td><td>45</td><td>%</td><td>44%</td></tr></table>
    <p>Item 8. Financial Statements</p><p>Balance sheet.</p>
    </body></html>"""


def test_blocks_classify_data_and_layout_tables():
    blocks = C.html_to_blocks(filing_html())
    texts = [b.text for b in blocks]
    assert "Item 1A. Risk Factors" in texts  # one-cell layout table became a text block
    data = [b for b in blocks if b.kind == "table"]
    assert any(
        "| Revenue | $281,724 | 245,122 |" in b.text for b in data
    )  # "$" merged into the number
    assert not any("EntityCentralIndexKey" in t for t in texts)


def test_sections_skip_toc_and_running_headers():
    sections = C.find_sections(C.html_to_blocks(filing_html()))
    assert [s.item for s in sections] == ["1", "1A", "7"]
    item1 = " ".join(b.text for b in sections[0].blocks)
    assert "Our Company" in item1 and "228,000" in item1


def test_chunks_have_headers_headings_and_no_page_noise():
    chunks = C.chunk_filing(filing_html(), "MSFT", 2025, tok=TOK)
    assert all(c.text.startswith("MSFT · FY2025 · Item ") for c in chunks)
    assert [c.position for c in chunks] == list(range(len(chunks)))
    assert all(c.token_count <= C.TARGET_TOKENS + 60 for c in chunks)

    people = next(c for c in chunks if "228,000" in c.text)
    assert people.heading == "HUMAN CAPITAL RESOURCES"
    ai = next(c for c in chunks if "Issues in the use of AI" in c.text)
    assert (
        ai.item == "1A" and ai.heading == "Issues in the use of AI may result in harm"
    )
    assert not any(re.search(r"\n\n(12|PART I|Item 1)\n\n", c.text) for c in chunks)

    table = next(c for c in chunks if "| Revenue |" in c.text)
    assert (
        "Key Financial Results" in table.text
        and table.heading == "Key Financial Results"
    )


def test_long_paragraphs_split_with_overlap():
    body = " ".join(f"t{i}" for i in range(2000))
    section = C.Section("7", [C.Block("text", "Item 7. MD&A"), C.Block("text", body)])
    parts = C.chunk_section(section, "MSFT", 2025, tok=TOK, target=800, overlap=100)
    assert len(parts) == 3
    first, second = parts[0][1].split(), parts[1][1].split()
    assert first[-100:] == second[:100]  # 100-token overlap


def test_cross_referenced_mda_is_found_elsewhere():
    stub = "<p>The index to Management's Discussion and Analysis is presented on page 40.</p>"
    html = filing_html(item7_body=stub).replace(
        "<p>Item 8. Financial Statements</p>",
        "<p>Item 15. Exhibits</p><p>See index.</p>"
        "<p>Management's Discussion and Analysis of Financial Condition</p>"
        f"<p>Upstream earnings rose. {LOREM}</p>"
        "<p>Report of Independent Registered Public Accounting Firm</p><p>Opinion.</p>",
    )
    chunks = [c for c in C.chunk_filing(html, "CVX", 2025, tok=TOK) if c.item == "7"]
    text = " ".join(c.text for c in chunks)
    assert "Upstream earnings rose" in text and "Opinion." not in text


def test_without_header_option():
    chunks = C.chunk_filing(filing_html(), "MSFT", 2025, tok=TOK, with_header=False)
    assert not any(c.text.startswith("MSFT ·") for c in chunks)


def test_header_v2_names_company_and_fiscal_year_end():
    from datetime import date

    chunks = C.chunk_filing(
        filing_html(), "MSFT", 2025, tok=TOK, header="v2", period_end=date(2025, 6, 30)
    )
    first = chunks[0].text.split("\n\n")[0]
    assert first.startswith(
        "Microsoft (MSFT) · fiscal year 2025, ended June 30, 2025 · Item 1"
    )
    with pytest.raises(ValueError, match="period_end"):
        C.chunk_filing(filing_html(), "MSFT", 2025, tok=TOK, header="v2")


def test_split_then_make_records_matches_chunk_filing_and_places_context():
    raw, sections = C.split_filing(filing_html(), "MSFT", 2025, tok=TOK)
    assert [r.item for r in raw] == [
        c.item for c in C.chunk_filing(filing_html(), "MSFT", 2025, tok=TOK)
    ]
    assert (
        len(sections) == 3 and "228,000" in sections[raw[0].section + 0] + sections[0]
    )
    ctx = [f"context {i}" for i in range(len(raw))]
    recs = C.make_records(raw, "MSFT", 2025, tok=TOK, contexts=ctx)
    header, context, body = recs[0].text.split("\n\n", 2)
    assert header.startswith("MSFT · FY2025") and context == "context 0"
    assert body.startswith(raw[0].body[:20])
    plain = C.make_records(raw, "MSFT", 2025, tok=TOK)
    assert recs[0].content_hash != plain[0].content_hash  # stored as a different chunk


@pytest.mark.skipif(
    not os.environ.get("TEST_DATABASE_URL"), reason="TEST_DATABASE_URL not set"
)
def test_store_chunks_replaces_only_on_change():
    import psycopg

    with psycopg.connect(os.environ["TEST_DATABASE_URL"]) as conn:
        conn.execute("DELETE FROM documents")
        doc_id = conn.execute(
            "INSERT INTO documents (ticker, company, cik, fiscal_year, period_end, filed, accession, sec_url) "
            "VALUES ('MSFT', 'MICROSOFT CORP', 789019, 2025, '2025-06-30', '2025-07-30', 'acc-1', 'u') RETURNING id"
        ).fetchone()[0]
        chunks = C.chunk_filing(filing_html(), "MSFT", 2025, tok=TOK)
        assert C.store_chunks(conn, doc_id, "MSFT", 2025, "section-800", chunks)
        assert not C.store_chunks(
            conn, doc_id, "MSFT", 2025, "section-800", chunks
        )  # unchanged
        n, hit = conn.execute(
            "SELECT count(*), bool_or(tsv @@ websearch_to_tsquery('english', 'human capital')) FROM chunks"
        ).fetchone()
        assert n == len(chunks) and hit
        conn.execute("DELETE FROM documents")
        conn.commit()
