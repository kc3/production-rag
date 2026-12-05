"""Naive RAG baseline: fixed 512-token chunks, Titan embeddings, NumPy cosine search, Claude answer.

No framework on purpose. This is ablation row 1, the reference every later
improvement (hybrid search, reranking, chunk header lines) is measured against,
so it stays deliberately simple: no overlap, no metadata in the embedded text,
no filters, no reranking.

CLI:
    python -m rag_app.naive.pipeline build --ticker MSFT
    python -m rag_app.naive.pipeline ask "What AI-related risks did Microsoft list in FY2025?"

Environment:
    AWS_PROFILE / AWS_REGION   Bedrock credentials (e.g. rag-admin, us-east-1)
    RAG_EMBED_MODEL            default amazon.titan-embed-text-v2:0
    RAG_CHAT_MODEL             default global.anthropic.claude-haiku-4-5-20251001-v1:0
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data" / "raw"

CHUNK_TOKENS = 512
TOP_K = 5
EMBED_DIM = 1024
MAX_CONCURRENCY = 8
NOT_FOUND = "Not found in the filings."

BACKEND = os.environ.get("RAG_BACKEND", "bedrock")  # "bedrock" or "ollama"
# Ollama's OpenAI-compatible endpoint. Inside Docker, set RAG_OLLAMA_URL to
# http://host.docker.internal:11434/v1.
OLLAMA_URL = os.environ.get("RAG_OLLAMA_URL", "http://localhost:11434/v1")
_MODEL_DEFAULTS = {
    "bedrock": (
        "amazon.titan-embed-text-v2:0",
        "global.anthropic.claude-haiku-4-5-20251001-v1:0",
    ),
    "ollama": ("mxbai-embed-large", "qwen2.5:7b"),
}
if BACKEND not in _MODEL_DEFAULTS:
    raise ValueError(f"RAG_BACKEND must be one of {sorted(_MODEL_DEFAULTS)}")
EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL", _MODEL_DEFAULTS[BACKEND][0])
CHAT_MODEL = os.environ.get("RAG_CHAT_MODEL", _MODEL_DEFAULTS[BACKEND][1])
# One index per backend, so switching backends never mixes vectors from two models.
# Override with RAG_INDEX_DIR to point somewhere else.
INDEX_DIR = Path(
    os.environ.get("RAG_INDEX_DIR") or ROOT / "data" / "index" / f"naive-{BACKEND}"
)

SYSTEM_PROMPT = f"""You answer questions about SEC 10-K filings using only the numbered context passages.
Rules:
- Use only facts stated in the passages. Quote numbers exactly as written.
- Cite every claim with its passage number, like [2]. Cite several when needed, like [1][3].
- Say which company and fiscal year each fact comes from.
- If the passages do not contain the answer, reply exactly: {NOT_FOUND}"""


@dataclass(frozen=True)
class Chunk:
    id: str
    ticker: str
    fiscal_year: int
    position: int
    text: str


# --- Parsing ---------------------------------------------------------------


def html_to_text(html: bytes | str) -> str:
    """Extract readable text from a 10-K, dropping inline-XBRL metadata and hidden blocks."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    for tag in soup.find_all(["script", "style", "ix:header"]):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none", re.IGNORECASE)):
        tag.decompose()

    text = soup.get_text(separator="\n")
    lines = (re.sub(r"[ \t ]+", " ", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line)


# --- Chunking --------------------------------------------------------------


@cache
def _encoding() -> Any:
    import tiktoken

    # cl100k_base approximates Titan's tokenizer, which is not published.
    # 512 cl100k tokens stays far below Titan V2's 8,192-token input limit.
    return tiktoken.get_encoding("cl100k_base")


def chunk_text(
    text: str,
    size: int = CHUNK_TOKENS,
    encode: Callable[[str], list[int]] | None = None,
    decode: Callable[[list[int]], str] | None = None,
) -> list[str]:
    """Split text into consecutive, non-overlapping windows of `size` tokens."""
    if size <= 0:
        raise ValueError("size must be positive")
    encode = encode or _encoding().encode
    decode = decode or _encoding().decode
    tokens = encode(text)
    return [decode(tokens[i : i + size]) for i in range(0, len(tokens), size)]


def load_chunks(
    tickers: Sequence[str] | None = None, raw_dir: Path = RAW_DIR
) -> list[Chunk]:
    """Chunk every data/raw/{TICKER}/{YEAR}/10-K.htm, optionally limited to some tickers."""
    wanted = {t.upper() for t in tickers} if tickers else None
    chunks: list[Chunk] = []
    for path in sorted(raw_dir.glob("*/*/10-K.htm")):
        ticker, year = path.parent.parent.name, int(path.parent.name)
        if wanted and ticker not in wanted:
            continue
        for i, text in enumerate(chunk_text(html_to_text(path.read_bytes()))):
            chunks.append(Chunk(f"{ticker}-{year}-{i:04d}", ticker, year, i, text))
    return chunks


# --- Bedrock ---------------------------------------------------------------


def bedrock_client() -> Any:
    import boto3
    from botocore.config import Config

    return boto3.client(
        "bedrock-runtime",
        config=Config(retries={"max_attempts": 8, "mode": "adaptive"}),
    )


def ollama_client() -> Any:
    from openai import OpenAI

    # Ollama ignores the API key; the OpenAI SDK just requires a non-empty value.
    return OpenAI(base_url=OLLAMA_URL, api_key="ollama")


def make_client() -> Any:
    return ollama_client() if BACKEND == "ollama" else bedrock_client()


def _embed_one(client: Any, text: str) -> list[float]:
    if BACKEND == "ollama":
        resp = client.embeddings.create(model=EMBED_MODEL, input=text)
        return resp.data[0].embedding
    body = json.dumps({"inputText": text, "dimensions": EMBED_DIM, "normalize": True})
    resp = client.invoke_model(
        modelId=EMBED_MODEL,
        body=body,
        contentType="application/json",
        accept="application/json",
    )
    return json.loads(resp["body"].read())["embedding"]


async def embed_texts(
    texts: Sequence[str], client: Any = None, concurrency: int = MAX_CONCURRENCY
) -> np.ndarray:
    """Embed texts concurrently. boto3 is blocking, so each call runs in a worker thread."""
    client = client or make_client()
    sem = asyncio.Semaphore(concurrency)

    async def one(text: str) -> list[float]:
        async with sem:
            return await asyncio.to_thread(_embed_one, client, text)

    vectors = await asyncio.gather(*(one(t) for t in texts))
    arr = np.asarray(vectors, dtype=np.float32).reshape(len(texts), EMBED_DIM)
    # top_k relies on unit vectors (dot product = cosine). Titan normalizes already;
    # Ollama models may not, so normalize here for both backends.
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def generate(client: Any, question: str, chunks: Sequence[Chunk]) -> str:
    context = "\n\n".join(
        f"[{n}] ({c.ticker} FY{c.fiscal_year})\n{c.text}"
        for n, c in enumerate(chunks, 1)
    )
    if BACKEND == "ollama":
        resp = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Context passages:\n\n{context}\n\nQuestion: {question}",
                },
            ],
            max_tokens=800,
            temperature=0,
        )
        return (resp.choices[0].message.content or "").strip()
    resp = client.converse(
        modelId=CHAT_MODEL,
        system=[{"text": SYSTEM_PROMPT}],
        messages=[
            {
                "role": "user",
                "content": [
                    {"text": f"Context passages:\n\n{context}\n\nQuestion: {question}"}
                ],
            }
        ],
        inferenceConfig={"maxTokens": 800, "temperature": 0},
    )
    return resp["output"]["message"]["content"][0]["text"].strip()


# --- Index -----------------------------------------------------------------


def top_k(
    vectors: np.ndarray, query: np.ndarray, k: int = TOP_K
) -> list[tuple[int, float]]:
    """Indices and scores of the k most similar rows. Vectors are unit-length, so dot = cosine."""
    if len(vectors) == 0:
        return []
    scores = vectors @ query
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return [(int(i), float(scores[i])) for i in idx]


def save_index(
    chunks: Sequence[Chunk], vectors: np.ndarray, index_dir: Path = INDEX_DIR
) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(index_dir / "vectors.npy", vectors)
    with open(index_dir / "chunks.jsonl", "w") as f:
        f.writelines(json.dumps(asdict(c)) + "\n" for c in chunks)
    meta = {
        "embed_model": EMBED_MODEL,
        "dim": EMBED_DIM,
        "chunk_tokens": CHUNK_TOKENS,
        "chunks": len(chunks),
    }
    (index_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def load_index(index_dir: Path = INDEX_DIR) -> tuple[list[Chunk], np.ndarray]:
    if not (index_dir / "vectors.npy").exists():
        raise FileNotFoundError(
            f"No index at {index_dir}. Run: python -m rag_app.naive.pipeline build --ticker MSFT"
        )
    # Vectors from different embedding models live in different spaces. Searching
    # them with another model's query embeddings returns wrong results without error.
    meta_path = index_dir / "meta.json"
    if meta_path.exists():
        built_with = json.loads(meta_path.read_text()).get("embed_model")
        if built_with != EMBED_MODEL:
            raise ValueError(
                f"Index at {index_dir} was built with {built_with!r}, but the active "
                f"embedding model is {EMBED_MODEL!r}. Rebuild the index with the same "
                "RAG_BACKEND/RAG_EMBED_MODEL, or point at a different index."
            )
    vectors = np.load(index_dir / "vectors.npy")
    with open(index_dir / "chunks.jsonl") as f:
        chunks = [Chunk(**json.loads(line)) for line in f]
    return chunks, vectors


def build_index(tickers: Sequence[str] | None = None, client: Any = None) -> int:
    chunks = load_chunks(tickers)
    if not chunks:
        raise SystemExit(
            f"No filings found under {RAW_DIR}. Run scripts/download_filings.py first."
        )
    vectors = asyncio.run(embed_texts([c.text for c in chunks], client))
    save_index(chunks, vectors)
    return len(chunks)


# --- Pipeline --------------------------------------------------------------


class NaivePipeline:
    def __init__(self, index_dir: Path = INDEX_DIR, client: Any = None) -> None:
        self.client = client or make_client()
        self.chunks, self.vectors = load_index(index_dir)

    def retrieve(self, question: str, k: int = TOP_K) -> list[tuple[Chunk, float]]:
        query = asyncio.run(embed_texts([question], self.client))[0]
        return [(self.chunks[i], score) for i, score in top_k(self.vectors, query, k)]

    def run(self, question: str, k: int = TOP_K) -> dict[str, Any]:
        """Answer a question. Returns the shape eval/run_ragas.py expects, plus sources."""
        hits = self.retrieve(question, k)
        chunks = [c for c, _ in hits]
        return {
            "answer": generate(self.client, question, chunks),
            "contexts": [c.text for c in chunks],
            "sources": [{"id": c.id, "score": round(s, 4)} for c, s in hits],
        }


def main() -> None:
    ap = argparse.ArgumentParser(prog="rag_app.naive.pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser(
        "build", help="Chunk and embed filings from data/raw into data/index/naive"
    )
    b.add_argument(
        "--ticker", action="append", help="Limit to these tickers (repeatable)"
    )
    a = sub.add_parser("ask", help="Answer a question from the index")
    a.add_argument("question")
    a.add_argument("-k", type=int, default=TOP_K)
    args = ap.parse_args()

    if args.cmd == "build":
        n = build_index(args.ticker)
        print(f"Indexed {n} chunks into {INDEX_DIR.relative_to(ROOT)}")
    else:
        result = NaivePipeline().run(args.question, args.k)
        print(result["answer"], "\n\nSources:")
        for s in result["sources"]:
            print(f"  {s['id']}  score={s['score']}")


if __name__ == "__main__":
    main()
