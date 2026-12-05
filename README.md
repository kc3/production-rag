# production-rag

Cited question answering over SEC 10-K filings: section-aware ingest, pgvector retrieval with metadata filters, and an evaluation harness that measures every change.

**Status:** Weeks 1–2 of 5 complete — naive baseline, full ingest pipeline, dense retrieval and retrieval metrics. Hybrid search, reranking, the API and AWS deployment are next ([roadmap](#roadmap)).

## Results so far

Retrieval only (no answer generation, no LLM judge), on the 24 answerable questions of a 30-question golden set across all 10 companies. Titan Text Embeddings V2 throughout.

| # | Setup | hit@6 | MRR@20 | Evidence recall@6 |
| --- | --- | --- | --- | --- |
| 1 | Naive: fixed 512-token windows over the whole filing, NumPy search | 0.58 | 0.33 | 0.52 |
| 1b | Section-aware chunks with header lines (Items 1, 1A, 7), pgvector | **0.83** | **0.62** | **0.81** |
| — | 1b with each question's true ticker and year as filters (ceiling for filter extraction) | 0.96 | 0.79 | 0.94 |

- **hit@6**: share of questions whose evidence is in the 6 chunks the LLM sees. **MRR@20**: mean of 1/rank of the first relevant chunk. **Evidence recall@6**: share of all evidence passages found in the top 6 (matters for multi-year questions).
- Section-aware chunking with header lines raised hit@6 by 0.25 and nearly doubled MRR. Rows 1 → 1b change several things at once (scope, chunking, headers); a header-only ablation is planned.
- Most remaining misses retrieve the right company but the wrong fiscal year. Perfect filters close most of that gap, which makes filter extraction the first Week 3 task.

The Week 1 end-to-end baseline (naive pipeline, 10 MSFT questions, Claude Sonnet as Ragas judge): faithfulness 0.88, answer relevancy 0.71, context precision 0.36, context recall 0.81, refusal accuracy 0.00. It will be re-run on the 30-question set in Week 4.

## How it works

```mermaid
flowchart LR
  M[corpus.yaml<br/>30 filings, checksums] --> F[ingest.edgar<br/>fetch + verify]
  F --> S[(raw store<br/>local or S3)]
  S --> C[ingest.chunking<br/>Items 1/1A/7, tables,<br/>header lines]
  C --> PG[(Postgres + pgvector<br/>chunks, tsvector, HNSW)]
  PG --> E[ingest.embed<br/>Titan V2 / bge-m3]
  E --> PG
  Q[question] --> V[retrieval.vector<br/>filtered dense search]
  PG --> V
  V --> R[top-k chunks]
```

1. **Corpus** — 10 companies (AAPL, MSFT, NVDA, AMZN, GOOGL, META, JPM, JNJ, CVX, WMT) × fiscal years 2023–2025, original 10-Ks only, locked in `data/corpus.yaml` with accession numbers and SHA-256 checksums.
2. **Ingest** — `rag_app.ingest.edgar` downloads and verifies filings and registers them in `documents`; `rag_app.ingest.chunking` splits Items 1, 1A and 7 into ~800-token chunks; `rag_app.ingest.embed` stores one vector per chunk per embedding model.
3. **Retrieval** — `rag_app.retrieval.vector` runs cosine search in pgvector, scoped to one embedding model and chunk set, with ticker, year and Item filters.
4. **Evaluation** — `eval/retrieval_metrics.py` (hit@6, MRR, evidence recall; free and deterministic) and `eval/run_ragas.py` (end-to-end, Claude Sonnet judge). Runs are recorded in the `eval_runs` table.

## Run it locally

Needs Docker, Python 3.12, [uv](https://docs.astral.sh/uv/), and AWS credentials with Bedrock access (or [Ollama](docs/ollama.md) for a fully local setup).

```bash
cp .env.example .env                      # set SEC_CONTACT; defaults use Bedrock in us-east-1
uv pip install -e ".[dev]"
docker compose up -d                      # Postgres 17 + pgvector
set -a && source .env && set +a
aws sso login --profile rag-admin

uv run alembic upgrade head               # schema
uv run python -m rag_app.ingest.edgar     # download 30 filings (~2 min)
uv run python -m rag_app.ingest.chunking  # ~4,200 chunks
uv run python -m rag_app.ingest.embed     # embed with Titan V2 (a few minutes, cents)

uv run python -m rag_app.retrieval.vector "How fast did Azure grow?" --ticker MSFT --year 2025
uv run python eval/retrieval_metrics.py --record
uv run pytest -q                          # set TEST_DATABASE_URL to a scratch DB for integration tests
```

Local models instead of Bedrock: `scripts/ollama-serve.sh`, then `--embedder ollama:bge-m3`. See [docs/ollama.md](docs/ollama.md).

## Repository layout

```
src/rag_app/
  naive/pipeline.py      Week 1 baseline: 512-token chunks, NumPy search, Claude answer
  ingest/                edgar.py (fetch + store), chunking.py (sections), embed.py (vectors)
  providers/embed.py     Embedder interface: Bedrock Titan V2, Ollama
  retrieval/vector.py    Filtered dense search on pgvector
migrations/              Alembic, hand-written (0001_initial_schema.py)
eval/                    dataset.jsonl (golden set), retrieval_metrics.py, run_ragas.py
scripts/                 lock_corpus.py, ollama-serve.sh
data/corpus.yaml         Locked list of filings with checksums
```

## Design decisions

| Decision | Instead of | Why |
| --- | --- | --- |
| **Domain:** 10-K Items 1, 1A and 7 for 10 large companies, FY2023–2025 | A wiki or docs corpus | Public and free, answers are checkable facts, and near-identical wording across years makes retrieval genuinely hard. Item 8 tables are out of scope for v1. XOM was replaced by CVX when its filings could not be resolved. |
| **Locked corpus manifest** with accession numbers and checksums | Downloading "latest" filings | Every eval run sees the same bytes; a changed filing is an error, not a silent drift. |
| **Naive pipeline first**, no framework | Starting with LangChain | Establishes ablation row 1 and makes every later component's value measurable. |
| **Golden set matched by evidence quotes**, not chunk IDs | Labelling gold chunk IDs | One golden set grades any chunking strategy. 30 questions: 18 single-fact, 6 cross-year or cross-company, 6 unanswerable. |
| **Retrieval metrics separate from Ragas** | Judging everything with an LLM | hit@6 and MRR are free, deterministic and fast enough for every commit, and isolate retrieval failures from generation failures. |
| **Judge model differs from answer model** (Sonnet judges Haiku) | Same model for both | A model grades its own output leniently. Refusal accuracy is an exact match, not judged. |
| **Postgres + pgvector** as the single store | Pinecone, Qdrant, Chroma | Chunks, vectors, keyword index, logs, cache and eval runs in one database, on standard RDS. |
| **One vector per (chunk, embedding model)** | One embedding column | Models never mix; Titan and local vectors live side by side, and every query filters on the model. |
| **Section-aware chunking**: Item boundaries, ~800 tokens, 100 overlap, tables whole | Fixed windows | Measured +0.25 hit@6 over the naive baseline. Handles real filer quirks (MSFT running headers, AMZN/WMT layout tables, CVX/JPM MD&A outside Item 7). |
| **Header line on every chunk** (`MSFT · FY2025 · Item 1A Risk Factors · <subheading>`) | LLM-written context per chunk (Contextual Retrieval) | Free and deterministic, and targets the main failure (company and year confusion). LLM context is a planned optional ablation. |
| **Postgres full text (`ts_rank_cd`) for keyword search** | BM25 (`pg_search`, `rank-bm25`) | Hybrid fusion (RRF) uses ranks only, and it stays on standard RDS. Revisit if keyword recall turns out to be the bottleneck. |
| **HNSW** (m=16, ef_construction=64) with `hnsw.iterative_scan` on pgvector 0.8+ | IVFFlat, or no filtering in SQL | Filtered queries still return a full top k. Measured: broad queries use the index in 3–5 ms; selective filters fall back to an exact scan of matching rows. |
| **psycopg 3 (async) everywhere** | asyncpg for the app, psycopg for migrations | One Postgres driver across migrations, ingest and the API; pgvector supports it directly. |
| **Hand-written Alembic migrations**, URL from `DATABASE_URL` only | Autogenerate, `alembic.ini` | Autogenerate does not understand vector columns, HNSW options or generated columns; no credentials in the repo. |
| **Titan Text Embeddings V2** (1,024-d) by default; **bge-m3** locally | `mxbai-embed-large` | Titan needs no API keys on AWS (IAM role). mxbai's 512-token window would truncate ~800-token chunks; bge-m3 takes 8K tokens and has the same 1,024 dimensions. |
| **Pluggable providers** via `"provider:model"` specs | Hard-coded models | Swapping vendors (Bedrock, Ollama; OpenAI, Gemini and Azure OpenAI planned) is a config change plus an eval run. |
| **Ollama runs natively on macOS** | Ollama in Docker | Docker on macOS cannot use the Apple GPU. The Docker profile remains for Linux and CI. |
| **Storage interface** for raw filings (local folder or S3) | Hard-coded paths | The same ingest code runs on a laptop and on AWS. |

## Evaluation

- **Golden set** (`eval/dataset.jsonl`): each row has a question, a reference answer, a type, and evidence quotes copied verbatim from the filing. Unanswerable questions were checked against all three years of the company's filings.
- **Retrieval metrics**: `python eval/retrieval_metrics.py [--oracle-filters] [--retriever naive] [--chunker ...] --record`
- **End-to-end**: `python eval/run_ragas.py --dataset eval/dataset.jsonl --out eval/results.json`
- **CI**: `ruff` and `pytest` on every push. Database tests run when `TEST_DATABASE_URL` is set. The Ragas gate (`eval.yml`) needs Bedrock credentials in CI, which arrive with the AWS setup in Week 5.

## Roadmap

- **Week 3** — filter extraction (ticker/year from the question), keyword search with RRF fusion, one search per entity for comparison questions, cross-encoder reranking, cited generation with an abstain gate, async FastAPI with SSE streaming.
- **Week 4** — ablation table across all configurations, 30-question Ragas baseline, CI eval gate that blocks regressions.
- **Week 5** — AWS: ECS Fargate, RDS with pgvector, Terraform, OIDC deploys, scale-to-zero.
- **Then** — local small models compared with hosted ones (Project 2), and tracing, dashboards and online evaluation with Langfuse (Project 3).

## TODO

- [ ] Once the repo is public, enable secret scanning and push protection:
  ```
  gh api -X PATCH repos/kc3/production-rag \
    -F "security_and_analysis[secret_scanning][status]=enabled" \
    -F "security_and_analysis[secret_scanning_push_protection][status]=enabled"
  ```
  This returns 422 while the repo is private, because secret scanning there requires GitHub Advanced Security.
