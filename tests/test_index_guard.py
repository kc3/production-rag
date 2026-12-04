"""Offline tests: load_index refuses an index built with a different embedding model."""

import json

import numpy as np
import pytest

from rag_app.naive import pipeline as p


def _write_index(index_dir, embed_model):
    index_dir.mkdir(parents=True)
    np.save(index_dir / "vectors.npy", np.zeros((1, p.EMBED_DIM), dtype=np.float32))
    (index_dir / "chunks.jsonl").write_text(
        json.dumps(
            {
                "id": "a-0",
                "ticker": "A",
                "fiscal_year": 2025,
                "position": 0,
                "text": "t",
            }
        )
        + "\n"
    )
    (index_dir / "meta.json").write_text(json.dumps({"embed_model": embed_model}))


def test_load_index_accepts_matching_embed_model(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "EMBED_MODEL", "model-x")
    _write_index(tmp_path / "idx", "model-x")
    chunks, vectors = p.load_index(tmp_path / "idx")
    assert len(chunks) == 1 and vectors.shape == (1, p.EMBED_DIM)


def test_load_index_rejects_mismatched_embed_model(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "EMBED_MODEL", "model-y")
    _write_index(tmp_path / "idx", "model-x")
    with pytest.raises(ValueError, match="built with 'model-x'"):
        p.load_index(tmp_path / "idx")
