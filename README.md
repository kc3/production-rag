# production-rag

Cited question answering over SEC 10-K filings: section-aware ingest, pgvector retrieval with metadata filters, and an evaluation harness that measures every change.

**Status:** Weeks 1–3 of 5 complete: ingest, hybrid retrieval with filter extraction and reranking, cited generation that refuses when the filings don't answer, and a streaming API with tracing. The eval gate in CI and AWS deployment are next ([roadmap](#roadmap)).

## Results so far

Retrieval only (no answer generation, no LLM judge), on the 24 answerable questions of a 30-question golden set across all 10 companies. Titan Text Embeddings V2 throughout.

| # | Setup | hit@6 | MRR@20 | Evidence recall@6 |
| --- | --- | --- | --- | --- |
| 1 | Naive: fixed 512-token windows over the whole filing, NumPy search | 0.58 | 0.33 | 0.52 |
| 1b | Section-aware chunks with header lines (Items 1, 1A, 7), pgvector | **0.83** | **0.62** | **0.81** |
| — | 1b with each question's true ticker and year as filters (ceiling for filter extraction) | 0.96 | 0.79 | 0.94 |
| 2 | Keyword only: Postgres full text, `ts_rank` | 0.63 | 0.51 | 0.58 |
| 3 | Hybrid: dense + keyword fused with RRF (k = 60) | 0.88 | 0.69 | 0.82 |
| 4 | 3 + ticker/year filters extracted from the question, one search per company or year | 0.96 | 0.79 | 0.96 |
| 5 | **4 + Cohere Rerank 3.5 on Bedrock** (current pipeline) | **1.00** | **0.90** | **0.98** |
| — | 4 + bge-reranker-v2-m3, local | 0.96 | 0.85 | 0.96 |

- **hit@6**: share of questions whose evidence is in the 6 chunks the LLM sees. **MRR@20**: mean of 1/rank of the first relevant chunk. **Evidence recall@6**: share of all evidence passages found in the top 6 (matters for multi-year questions).
- Section-aware chunking with header lines raised hit@6 by 0.25 and nearly doubled MRR. Rows 1 → 1b change several things at once (scope, chunking, headers); a header-only ablation is planned.
- After 1b, most misses retrieved the right company but the wrong fiscal year. Rule-based filter extraction gets every ticker right and makes no wrong year filter on the 30 golden questions, and running one search per company or year stops one year's wording from crowding out the other's.
- Hybrid search fixes exact-term questions that dense search ranks low (jpm-001's evidence moves from outside the top 20 to rank 4). The reranker fixes the order: every answerable question now has its evidence in the top 6, and the right chunk is usually first.
- Reranking costs ~0.5 s per question at p50 with Cohere; the local bge reranker took ~3 s on an Apple GPU and did worse on cross-year questions, so it is kept for offline work only.

**End to end** (all 30 questions, Claude Haiku 4.5 answering, current pipeline): refusal accuracy **1.00** on the 6 unanswerable questions (0.00 for the Week 1 baseline), **0** false refusals on the 24 answerable ones, and every answer cites a passage it was given. About 1.4 s per question (retrieval ~0.4 s, generation ~1 s at p50) and ~$0.0035 per uncached question. The Ragas scores (faithfulness, context precision, ...) on the 30-question set are re-baselined in Week 4; the Week 1 baseline on 10 MSFT questions was faithfulness 0.88, answer relevancy 0.71, context precision 0.36, context recall 0.81.

## How it works

```mermaid
flowchart LR
  M[corpus.yaml<br/>30 filings, checksums] --> F[ingest.edgar<br/>fetch + verify]
  F --> S[(raw store<br/>local or S3)]
  S --> C[ingest.chunking<br/>Items 1/1A/7, tables,<br/>header lines]
  C --> PG[(Postgres + pgvector<br/>chunks, tsvector, HNSW)]
  PG --> E[ingest.embed<br/>Titan V2 / bge-m3]
  E --> PG
  Q[question] --> X[retrieval.filters<br/>tickers + years]
  X --> H[retrieval.hybrid<br/>dense + keyword, RRF<br/>one search per entity]
  PG --> H
  H --> RR[retrieval.rerank<br/>Cohere Rerank 3.5]
  RR --> G[generation.chain<br/>abstain gate, Claude Haiku,<br/>citation check]
  G --> A[api.main<br/>/v1/ask, SSE stream]
  A --> L[(query_log,<br/>answer_cache)]
```

1. **Corpus** — 10 companies (AAPL, MSFT, NVDA, AMZN, GOOGL, META, JPM, JNJ, CVX, WMT) × fiscal years 2023–2025, original 10-Ks only, locked in `data/corpus.yaml` with accession numbers and SHA-256 checksums.
2. **Ingest** — `rag_app.ingest.edgar` downloads and verifies filings and registers them in `documents`; `rag_app.ingest.chunking` splits Items 1, 1A and 7 into ~800-token chunks; `rag_app.ingest.embed` stores one vector per chunk per embedding model.
3. **Retrieval** — `rag_app.retrieval.filters` pulls tickers and fiscal years out of the question. `rag_app.retrieval.hybrid` runs dense search (pgvector) and keyword search (Postgres full text) concurrently and fuses them with RRF, once per (company, year) for comparison questions. `rag_app.retrieval.rerank` reorders each search's 20 candidates with Cohere Rerank 3.5, and the top 6 go to the model.
4. **Generation** — `rag_app.generation.chain` refuses without an LLM call when nothing is retrieved (a year outside the corpus), otherwise asks Claude Haiku to answer from numbered passages with a citation per sentence, or to reply exactly "Not found in the filings." The answer is checked: citations must point at real passages, sentences with figures must be cited, and an answer with no valid citation is refused.
5. **API** — `rag_app.api.main` (FastAPI): `/v1/ask` returns JSON, `/v1/ask/stream` streams sources first and then the answer as Server-Sent Events. Exact repeats come from `answer_cache`; every request is logged to `query_log` with per-stage timings, tokens and a cost estimate; `/v1/feedback` records thumbs up or down. API keys, a per-key rate limit, `/healthz` and `/readyz`.
6. **Telemetry** — `rag_app.telemetry`: an OpenTelemetry trace per request with a span per stage (GenAI conventions for the model call, time to first token when streaming), request IDs on every log line, JSON logs. The exporter is off until Project 3 points it at Langfuse.
7. **Evaluation** — `eval/retrieval_metrics.py` (hit@6, MRR, evidence recall; free and deterministic) and `eval/run_ragas.py` (end-to-end, Claude Sonnet judge, plus refusal and citation checks). Runs are recorded in the `eval_runs` table.

## Run it locally

Needs Docker, Python 3.12, [uv](https://docs.astral.sh/uv/), and AWS credentials with Bedrock access (or [Ollama](docs/ollama.md) for a fully local setup).

```bash
cp .env.example .env                      # set SEC_CONTACT; defaults use Bedrock in us-east-1
uv sync --extra dev                       # add --extra local for the bge reranker (pulls in PyTorch)
docker compose up -d                      # Postgres 17 + pgvector
set -a && source .env && set +a
aws sso login --profile rag-admin

uv run alembic upgrade head               # schema
uv run python -m rag_app.ingest.edgar     # download 30 filings (~2 min)
uv run python -m rag_app.ingest.chunking  # ~4,200 chunks
uv run python -m rag_app.ingest.embed     # embed with Titan V2 (a few minutes, cents)

uv run python -m rag_app.generation.chain "How did AWS sales growth in 2025 compare with 2024?"
uv run python eval/retrieval_metrics.py --retriever hybrid --filters extracted --rerank bedrock:cohere.rerank-v3-5:0
uv run pytest -q                          # set TEST_DATABASE_URL to a scratch DB for integration tests

# The API (or: docker compose --profile api up --build)
uv run --env-file .env uvicorn rag_app.api.main:app
curl -N -X POST localhost:8000/v1/ask/stream -H 'content-type: application/json' \
  -d '{"question":"How did Meta'\''s headcount change between 2024 and 2025?"}'
```

Local models instead of Bedrock: `scripts/ollama-serve.sh`, then `--embedder ollama:bge-m3`. See [docs/ollama.md](docs/ollama.md).

## Repository layout

```
src/rag_app/
  naive/pipeline.py      Week 1 baseline: 512-token chunks, NumPy search, Claude answer
  ingest/                edgar.py (fetch + store), chunking.py (sections), embed.py (vectors)
  providers/             embed.py (Titan V2, Ollama), llm.py (Bedrock, Ollama, OpenAI; streaming)
  retrieval/             filters.py, vector.py (dense), keyword.py (full text), hybrid.py (RRF,
                         per-entity search), rerank.py (Cohere on Bedrock, local bge, Cohere API)
  generation/            prompts.py, citations.py (checks), chain.py (abstain gate, answer, stream)
  api/                   main.py (FastAPI routes, auth, SSE), store.py (cache, query log)
  telemetry.py           OpenTelemetry spans, request IDs, JSON logs
migrations/              Alembic, hand-written (0001_initial_schema.py)
eval/                    dataset.jsonl (golden set), retrieval_metrics.py, run_ragas.py
docs/decisions.md        Every decision with the numbers behind it, newest first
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
| **Postgres full text for keyword search**: the question's terms OR-ed, ranked with `ts_rank` | BM25 (`pg_search`, `rank-bm25`); `ts_rank_cd` | RRF uses ranks only, and it stays on standard RDS. `ts_rank` beat `ts_rank_cd` (0.54 vs 0.29 hit@6 keyword-only); AND-ed queries matched almost nothing for natural-language questions. |
| **Hybrid search fused with RRF (k = 60)**, equal weights | Dense only; weighted fusion | +0.04 hit@6 and evidence in the top 20 for every question, which is what a reranker needs. Tuning weights on 24 questions would be overfitting. |
| **Filter extraction by rules**, one search per (company, year) | An LLM call to extract filters; one combined search | Rules make no filter errors on the 30 golden questions, with no latency or cost. Per-entity search raised cross-year hit@6 from 0.60 to 0.80 before reranking. |
| **Cohere Rerank 3.5 on Bedrock**, inside each entity's search | bge-reranker-v2-m3 in the container; no reranker | hit@6 0.96 → 1.00, MRR 0.79 → 0.90 at ~0.5 s p50. bge was 6× slower on a Mac GPU, worse on cross-year questions, and needs PyTorch in the image. |
| **Refuse on no passages or by the model**, not on a reranker-score threshold | A score threshold; a separate "answerable?" LLM call | Unanswerable questions scored 0.70–0.77, inside the answerable range (0.62–0.98), so no threshold separates them. Haiku refused 4 of 4 when told to; out-of-corpus years are refused before any LLM call. |
| **Citation checks on every answer** | Trusting the model's citations | Markers to passages that don't exist are removed, uncited figures are flagged, and an answer with no valid citation is refused, so every answer can show its source. |
| **Exact-repeat cache and query log in Postgres** | Redis; a semantic cache | Same database, no new service. The cache key is the normalised question plus the model profile; ingest clears it when the corpus changes. |
| **OpenTelemetry spans per stage, exporter off by default** | Logging timings only | Traces show which stage and which per-entity search was slow. Project 3 turns the exporter on with a config change. |
| **HNSW** (m=16, ef_construction=64) with `hnsw.iterative_scan` on pgvector 0.8+ | IVFFlat, or no filtering in SQL | Filtered queries still return a full top k. Measured: broad queries use the index in 3–5 ms; selective filters fall back to an exact scan of matching rows. |
| **psycopg 3 (async) everywhere** | asyncpg for the app, psycopg for migrations | One Postgres driver across migrations, ingest and the API; pgvector supports it directly. |
| **Hand-written Alembic migrations**, URL from `DATABASE_URL` only | Autogenerate, `alembic.ini` | Autogenerate does not understand vector columns, HNSW options or generated columns; no credentials in the repo. |
| **Titan Text Embeddings V2** (1,024-d) by default; **bge-m3** locally | `mxbai-embed-large` | Titan needs no API keys on AWS (IAM role). mxbai's 512-token window would truncate ~800-token chunks; bge-m3 takes 8K tokens and has the same 1,024 dimensions. |
| **Pluggable providers** via `"provider:model"` specs | Hard-coded models | Swapping vendors (Bedrock, Ollama; OpenAI, Gemini and Azure OpenAI planned) is a config change plus an eval run. |
| **Ollama runs natively on macOS** | Ollama in Docker | Docker on macOS cannot use the Apple GPU. The Docker profile remains for Linux and CI. |
| **Storage interface** for raw filings (local folder or S3) | Hard-coded paths | The same ingest code runs on a laptop and on AWS. |

## Evaluation

- **Golden set** (`eval/dataset.jsonl`): each row has a question, a reference answer, a type, and evidence quotes copied verbatim from the filing. Unanswerable questions were checked against all three years of the company's filings.
- **Retrieval metrics**: `python eval/retrieval_metrics.py --retriever {pgvector,keyword,hybrid,naive} --filters {none,extracted,oracle} [--rerank SPEC] [--no-per-entity] --record`
- **End-to-end**: `python eval/run_ragas.py --dataset eval/dataset.jsonl --out eval/results.json --pipeline rag` (`--no-ragas` for refusal and citation checks only, without the judge)
- **Abstain calibration**: `python -m rag_app.generation.chain --calibrate` prints the top reranker score per golden question.
- **CI**: `ruff` and `pytest` on every push. Database tests run when `TEST_DATABASE_URL` is set. The Ragas gate (`eval.yml`) needs Bedrock credentials in CI, which arrive with the AWS setup in Week 5.

## Roadmap

- **Week 3 (done)** — filter extraction, keyword search with RRF fusion, one search per entity, Cohere reranking, cited generation with an abstain gate, async FastAPI with SSE streaming, answer cache, query log, OpenTelemetry tracing.
- **Week 4** — ablation table across all configurations, 30-question Ragas baseline, CI eval gate that blocks regressions.
- **Week 5** — AWS: ECS Fargate, RDS with pgvector, Terraform, OIDC deploys, scale-to-zero.
- **Then** — local small models compared with hosted ones (Project 2), and tracing, dashboards and online evaluation with Langfuse (Project 3).
