"""Offline tests for the naive pipeline: no AWS calls, no tokenizer download."""

import io
import json
from types import SimpleNamespace

import numpy as np
import pytest

from rag_app.naive import pipeline as p

# Whitespace "tokenizer" so tests don't need tiktoken's network download.
WORDS = {"encode": lambda s: s.split(" "), "decode": lambda toks: " ".join(toks)}


def test_html_to_text_drops_xbrl_header_and_hidden_blocks():
    html = """<html><body>
      <div style="display:none"><ix:header>dei:EntityCentralIndexKey 0000789019</ix:header></div>
      <div style="display: none">hidden boilerplate</div>
      <p>Item 1A.&nbsp;&nbsp;Risk   Factors</p><script>x()</script>
      <table><tr><td>Revenue</td><td>$245,122</td></tr></table>
    </body></html>"""
    text = p.html_to_text(html)
    assert "Item 1A. Risk Factors" in text
    assert "$245,122" in text
    assert "EntityCentralIndexKey" not in text
    assert "hidden boilerplate" not in text
    assert "x()" not in text


def test_chunk_text_fixed_windows_without_overlap():
    text = " ".join(f"w{i}" for i in range(1100))
    chunks = p.chunk_text(text, size=512, **WORDS)
    assert [len(c.split(" ")) for c in chunks] == [512, 512, 76]
    assert " ".join(chunks) == text  # nothing lost, nothing repeated


def test_chunk_text_rejects_bad_size():
    with pytest.raises(ValueError):
        p.chunk_text("a b", size=0, **WORDS)


def test_load_chunks_reads_raw_layout(tmp_path, monkeypatch):
    for ticker, year in [("MSFT", 2025), ("AAPL", 2025)]:
        d = tmp_path / ticker / str(year)
        d.mkdir(parents=True)
        (d / "10-K.htm").write_text("<p>" + " ".join(["word"] * 600) + "</p>")
    monkeypatch.setattr(p, "_encoding", lambda: SimpleNamespace(**WORDS))
    chunks = p.load_chunks(["msft"], raw_dir=tmp_path)
    assert [c.id for c in chunks] == ["MSFT-2025-0000", "MSFT-2025-0001"]
    assert {c.ticker for c in chunks} == {"MSFT"}


def test_top_k_orders_by_cosine():
    vecs = np.eye(4, dtype=np.float32)
    query = np.array([0.1, 0.9, 0.0, 0.4], dtype=np.float32)
    assert [i for i, _ in p.top_k(vecs, query, k=2)] == [1, 3]
    assert p.top_k(np.empty((0, 4), dtype=np.float32), query) == []


class FakeBedrock:
    """Stands in for the bedrock-runtime client."""

    def __init__(self):
        self.prompts = []

    def invoke_model(self, modelId, body, **_):
        text = json.loads(body)["inputText"]
        vec = np.zeros(p.EMBED_DIM, dtype=np.float32)
        vec[0 if "cloud" in text else 1] = 1.0
        return {"body": io.BytesIO(json.dumps({"embedding": vec.tolist()}).encode())}

    def converse(self, modelId, system, messages, inferenceConfig):
        self.prompts.append(messages[0]["content"][0]["text"])
        return {"output": {"message": {"content": [{"text": "Azure grew [1]."}]}}}


def test_build_save_load_and_run_end_to_end(tmp_path):
    client = FakeBedrock()
    chunks = [
        p.Chunk("MSFT-2025-0000", "MSFT", 2025, 0, "cloud revenue grew"),
        p.Chunk("MSFT-2025-0001", "MSFT", 2025, 1, "gaming segment"),
    ]
    vectors = p.asyncio.run(p.embed_texts([c.text for c in chunks], client))
    assert vectors.shape == (2, p.EMBED_DIM)

    p.save_index(chunks, vectors, tmp_path)
    pipe = p.NaivePipeline(index_dir=tmp_path, client=client)
    result = pipe.run("How did cloud do?", k=1)

    assert result["answer"] == "Azure grew [1]."
    assert result["contexts"] == ["cloud revenue grew"]
    assert result["sources"][0]["id"] == "MSFT-2025-0000"
    assert "[1] (MSFT FY2025)" in client.prompts[0]


def test_load_index_explains_missing_index(tmp_path):
    with pytest.raises(FileNotFoundError, match="build --ticker MSFT"):
        p.load_index(tmp_path / "nope")
