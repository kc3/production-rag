"""Tests for rag_app.providers.embed and rag_app.ingest.embed. Offline, except the
last test, which needs TEST_DATABASE_URL (Postgres + pgvector, migrated)."""

import asyncio
import io
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from rag_app.providers import embed as E


class FakeBedrock:
    def __init__(self):
        self.calls = []

    def invoke_model(self, modelId, body, **_):
        payload = json.loads(body)
        self.calls.append(payload)
        vec = np.zeros(E.EMBED_DIM)
        vec[len(payload["inputText"]) % E.EMBED_DIM] = 3.0  # not unit length on purpose
        return {"body": io.BytesIO(json.dumps({"embedding": vec.tolist()}).encode())}


class FakeOllama:
    def __init__(self):
        self.inputs = []
        self.embeddings = SimpleNamespace(create=self._create)

    async def _create(self, model, input):
        self.inputs.append(list(input))
        data = [
            SimpleNamespace(index=i, embedding=[1.0] * E.EMBED_DIM)
            for i in range(len(input))
        ]
        return SimpleNamespace(data=list(reversed(data)))  # out of order on purpose


def test_registry_parses_specs():
    assert isinstance(
        E.get_embedder("bedrock:amazon.titan-embed-text-v2:0", FakeBedrock()),
        E.BedrockTitanEmbedder,
    )
    emb = E.get_embedder("ollama:bge-m3", FakeOllama())
    assert isinstance(emb, E.OllamaEmbedder) and emb.model == "bge-m3"
    for bad in ("titan", "openai:text-embedding-3-small", "bedrock:"):
        with pytest.raises(ValueError):
            E.get_embedder(bad)


def test_bedrock_embedder_normalises_and_requests_1024_dims():
    client = FakeBedrock()
    emb = E.get_embedder("bedrock:amazon.titan-embed-text-v2:0", client)
    vecs = asyncio.run(emb.embed_documents(["a", "bb", "ccc"]))
    assert vecs.shape == (3, E.EMBED_DIM) and vecs.dtype == np.float32
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0)
    assert {c["dimensions"] for c in client.calls} == {1024}


def test_ollama_embedder_batches_keeps_order_and_prefixes_queries():
    client = FakeOllama()
    emb = E.OllamaEmbedder("mxbai-embed-large", client, batch_size=2)
    vecs = asyncio.run(emb.embed_documents(["a", "b", "c"]))
    assert vecs.shape == (3, E.EMBED_DIM)
    assert client.inputs == [["a", "b"], ["c"]]
    asyncio.run(emb.embed_query("what risks?"))
    assert client.inputs[-1] == [
        "Represent this sentence for searching relevant passages: what risks?"
    ]


def test_wrong_dimension_is_rejected():
    with pytest.raises(ValueError, match="1024"):
        E._normalise([[1.0, 2.0]])


@pytest.mark.skipif(
    not os.environ.get("TEST_DATABASE_URL"), reason="TEST_DATABASE_URL not set"
)
def test_embed_pending_fills_missing_vectors_once():
    import psycopg

    from rag_app.ingest import embed as ingest_embed

    with psycopg.connect(os.environ["TEST_DATABASE_URL"]) as conn:
        conn.execute("DELETE FROM documents")
        doc = conn.execute(
            "INSERT INTO documents (ticker, company, cik, fiscal_year, period_end, filed, accession, sec_url) "
            "VALUES ('MSFT', 'MICROSOFT CORP', 789019, 2025, '2025-06-30', '2025-07-30', 'acc-e', 'u') RETURNING id"
        ).fetchone()[0]
        for pos, text in enumerate(
            ["Azure revenue grew 34%", "We employed 228,000 people", "Risk: AI"]
        ):
            conn.execute(
                "INSERT INTO chunks (document_id, chunker, ticker, fiscal_year, item, position, text, "
                "token_count, content_hash) VALUES (%s, 'section-800', 'MSFT', 2025, '7', %s, %s, 5, repeat('a', 64))",
                (doc, pos, text),
            )
        conn.commit()

        emb = E.get_embedder("bedrock:amazon.titan-embed-text-v2:0", FakeBedrock())
        logs = []
        assert (
            asyncio.run(
                ingest_embed.embed_pending(conn, emb, batch_size=2, log=logs.append)
            )
            == 3
        )
        assert (
            asyncio.run(ingest_embed.embed_pending(conn, emb, log=logs.append)) == 0
        )  # resumable no-op

        # Nearest neighbour of a stored vector is its own chunk.
        from pgvector.psycopg import register_vector

        register_vector(conn)
        q = asyncio.run(emb.embed_query("Azure revenue grew 34%"))
        top = conn.execute(
            "SELECT c.text FROM chunk_embeddings e JOIN chunks c ON c.id = e.chunk_id "
            "WHERE e.embedding_model = %s ORDER BY e.embedding <=> %s LIMIT 1",
            (emb.model, q),
        ).fetchone()[0]
        assert top == "Azure revenue grew 34%"
        conn.execute("DELETE FROM documents")
        conn.commit()
