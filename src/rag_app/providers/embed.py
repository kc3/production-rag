"""Embedding providers.

Pick one with a spec string, "<provider>:<model>", from RAG_EMBEDDER or the CLI:

    bedrock:amazon.titan-embed-text-v2:0   (default; 1,024-d, 8,192-token input)
    ollama:bge-m3                          (local; 1,024-d, 8K context)

Every embedder returns unit-length float32 vectors, so cosine distance in
pgvector and dot products in NumPy agree. Documents and queries are embedded
separately because some models expect an instruction prefix on queries.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np

EMBED_DIM = 1024  # matches the vector(1024) column in chunk_embeddings
DEFAULT_SPEC = "bedrock:amazon.titan-embed-text-v2:0"
OLLAMA_URL = os.environ.get("RAG_OLLAMA_URL", "http://localhost:11434/v1")

# Models known to fit the schema, with any query instruction they were trained with.
KNOWN_MODELS: dict[str, dict[str, Any]] = {
    "amazon.titan-embed-text-v2:0": {"max_tokens": 8192, "query_prefix": ""},
    "bge-m3": {"max_tokens": 8192, "query_prefix": ""},
    # 512-token window: chunks of ~800 tokens get truncated. Kept for comparison only.
    "mxbai-embed-large": {
        "max_tokens": 512,
        "query_prefix": "Represent this sentence for searching relevant passages: ",
    },
}


class Embedder(Protocol):
    model: str  # stored in chunk_embeddings.embedding_model

    async def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...
    async def embed_query(self, text: str) -> np.ndarray: ...


def _normalise(vectors: Sequence[Sequence[float]]) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != EMBED_DIM:
        raise ValueError(f"expected vectors of {EMBED_DIM} dims, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.where(norms == 0, 1, norms)


class BedrockTitanEmbedder:
    """Titan Text Embeddings V2. One text per API call, so calls run concurrently."""

    def __init__(self, model: str, client: Any = None, concurrency: int = 8) -> None:
        if client is None:
            import boto3
            from botocore.config import Config

            client = boto3.client(
                "bedrock-runtime",
                config=Config(retries={"max_attempts": 8, "mode": "adaptive"}),
            )
        self.model, self.client, self.concurrency = model, client, concurrency

    def _embed_one(self, text: str) -> list[float]:
        body = json.dumps(
            {"inputText": text, "dimensions": EMBED_DIM, "normalize": True}
        )
        resp = self.client.invoke_model(
            modelId=self.model,
            body=body,
            contentType="application/json",
            accept="application/json",
        )
        return json.loads(resp["body"].read())["embedding"]

    async def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        sem = asyncio.Semaphore(self.concurrency)

        async def one(text: str) -> list[float]:
            async with sem:
                return await asyncio.to_thread(self._embed_one, text)

        return _normalise(await asyncio.gather(*(one(t) for t in texts)))

    async def embed_query(self, text: str) -> np.ndarray:
        return (await self.embed_documents([text]))[0]


class OllamaEmbedder:
    """Local models through Ollama's OpenAI-compatible endpoint, which accepts batches."""

    def __init__(self, model: str, client: Any = None, batch_size: int = 32) -> None:
        if client is None:
            from openai import AsyncOpenAI

            client = AsyncOpenAI(
                base_url=OLLAMA_URL, api_key="ollama"
            )  # key is ignored
        self.model, self.client, self.batch_size = model, client, batch_size
        self.query_prefix = KNOWN_MODELS.get(model, {}).get("query_prefix", "")

    async def _embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            resp = await self.client.embeddings.create(
                model=self.model, input=list(texts[i : i + self.batch_size])
            )
            vectors += [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]
        return _normalise(vectors)

    async def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return await self._embed(texts)

    async def embed_query(self, text: str) -> np.ndarray:
        return (await self._embed([self.query_prefix + text]))[0]


def get_embedder(spec: str | None = None, client: Any = None) -> Embedder:
    """Build an embedder from "<provider>:<model>" (default: RAG_EMBEDDER or Titan V2)."""
    spec = spec or os.environ.get("RAG_EMBEDDER") or DEFAULT_SPEC
    provider, sep, model = spec.partition(":")
    if not sep or not model:
        raise ValueError(f'embedder spec must look like "provider:model", got {spec!r}')
    if provider == "bedrock":
        return BedrockTitanEmbedder(model, client)
    if provider == "ollama":
        return OllamaEmbedder(model, client)
    raise ValueError(f"unknown embedding provider {provider!r}; use bedrock or ollama")
