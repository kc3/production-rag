# 10-K Analyst

Ask a question about the annual reports of ten large US companies and get a short answer that cites the filings it used. If the filings don't contain the answer, it says so.

**[Try the live demo](https://dktfnvy3w41zo.cloudfront.net)**. It is switched off when not in use to save cost; the page then shows recorded answers.

![Asking how Meta's headcount growth changed: the answer cites two filings, with the sentence used from each one highlighted](docs/demo.gif)

## The problem

A company's 10-K barely changes its wording from one year to the next. Ask for Microsoft's 2025 revenue and a simple search can easily return the 2023 paragraph, which reads almost the same. The model then answers fluently with the wrong year's figure. And when the filing doesn't hold the answer at all, it has to say so instead of guessing.

This project is a retrieval pipeline built around those two problems, and the measurements that show whether each part helps:

| On a 50-question golden set | Result |
| --- | --- |
| The right passage reaches the model | **40 of 40** answerable questions, up from 20 with a naive pipeline |
| The answer states the expected figures | **39 of 40** |
| It refuses when the filings don't say | **10 of 10**, and none of the 40 it should answer |
| Typical time and cost per question | 1.4 s, $0.0035 |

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
5. **API** — `rag_app.api.main` (FastAPI): `/v1/ask` returns JSON, `/v1/ask/stream` streams sources first and then the answer as Server-Sent Events. Exact repeats come from `answer_cache`; every request is logged to `query_log` with per-stage timings, tokens and a cost estimate; `/v1/feedback` records thumbs up or down. Optional API keys, a rate limit per key or visitor, a site-wide daily limit, `/healthz` and `/readyz`.
6. **Demo page** — `site/`: asks through the streaming endpoint, shows the sentence behind each citation, links to it on SEC.gov and marks which of the 30 filings were read and cited. While the API is asleep it shows answers recorded by `scripts/record_examples.py`.
7. **Telemetry** — `rag_app.telemetry`: an OpenTelemetry trace per request with a span per stage (GenAI conventions for the model call, time to first token when streaming), request IDs on every log line, JSON logs. The exporter is off by default; turning it on is a configuration change.
8. **Evaluation** — `eval/retrieval_metrics.py` (hit@6, MRR, evidence recall; free and deterministic) and `eval/run_ragas.py` (end-to-end, Claude Sonnet judge, plus refusal and citation checks). Runs are recorded in the `eval_runs` table.

## Running on AWS

```mermaid
flowchart LR
  V[Visitor] -->|HTTPS| CF[CloudFront]
  CF -->|demo page| S3S[(S3)]
  CF -->|API| ALB[Load balancer]
  subgraph VPC
    ALB --> T[ECS Fargate task<br/>migrate, then api]
    T --> DB[(RDS Postgres<br/>pgvector)]
  end
  T --> BR[Bedrock<br/>Titan, Cohere, Claude]
  T --> S3R[(S3<br/>raw filings)]
  GH[GitHub Actions] -->|OIDC| TF[Terraform]
  TF -.->|applies| VPC
```

- **Deploys** are one manual workflow: build an ARM image tagged with the commit, apply Terraform, publish the page, check the live address. GitHub gets short-lived credentials through OIDC, and no AWS keys are stored.
- **Cost** is about $60 a month awake and $3 asleep. `make sleep` removes the load balancer and the service and stops the database; `make wake` brings them back at the same address.
- **Limits** keep an open demo affordable: 500 questions a day for the whole site and 10 requests a minute per visitor.

[infra/README.md](infra/README.md) covers the first deploy, ingest, sleep and wake, and cost tracking.

## Results

### Retrieval

<!-- ablation:start -->
Retrieval only (no answer generation, no LLM judge), on the 40 answerable questions of a 50-question golden set across all 10 companies. Titan Text Embeddings V2 throughout. Generated by `eval/ablation.py` from the `eval_runs` table (2026-12-15, commit `754fdd4`).

| # | Setup | hit@6 | MRR@20 | Evidence recall@6 | Latency p50 / p95 (ms) | Rerank retries |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Naive: fixed 512-token windows over the whole filing, NumPy search | 0.50 | 0.29 | 0.42 | — | — |
| 1b | Section-aware chunks with header lines (Items 1, 1A, 7), pgvector | 0.75 | 0.58 | 0.72 | 110 / 137 | — |
| — | 1b with each question's true ticker and year as filters (ceiling for filter extraction) | 0.90 | 0.74 | 0.86 | 109 / 202 | — |
| 2 | Keyword only: Postgres full text, `ts_rank` | 0.62 | 0.44 | 0.57 | 6 / 10 | — |
| 3 | Hybrid: dense + keyword fused with RRF (k = 60) | 0.82 | 0.59 | 0.78 | 110 / 146 | — |
| 4 | 3 + ticker/year filters extracted from the question, one search per company or year | 0.95 | 0.73 | 0.93 | 114 / 177 | — |
| 5 | **4 + Cohere Rerank 3.5 on Bedrock (current pipeline)** | **1.00** | **0.88** | **0.97** | 383 / 3,032 | 15 |
| — | 5 with 10 rerank candidates per search instead of 20 | 1.00 | 0.89 | 0.96 | 2,394 / 4,053 | 46 |
| — | 5 with one rerank call per company or year instead of one per question | 1.00 | 0.88 | 0.97 | 2,511 / 7,277 | 58 |
| — | 5 on chunks without header lines | 1.00 | 0.83 | 0.97 | 2,416 / 3,599 | 43 |
| — | 5 on header v2 chunks (company name and fiscal year end in each header) | 1.00 | 0.86 | 0.99 | 2,303 / 4,073 | 44 |
| — | 5 on chunks with LLM-written context (contextual retrieval) | 1.00 | 0.85 | 0.99 | 2,393 / 3,717 | 46 |

Rerank retries are Bedrock throttling: a row with many was slowed by quota use, so its latency is not comparable with the others.
<!-- ablation:end -->

- **hit@6**: share of questions whose evidence is in the 6 chunks the model sees. **MRR@20**: mean of 1/rank of the first relevant chunk. **Evidence recall@6**: share of all evidence passages found in the top 6, which matters for multi-year questions.
- **Chunking by section** raised hit@6 from 0.50 to 0.75. After that, most misses found the right company but the wrong fiscal year.
- **Reading the company and year from the question**, then searching once for each, fixed most of those (0.82 to 0.95). It beats the row given the true filters (0.90) because that row runs a single search, where one year's wording crowds out the other's.
- **Reranking** put the evidence in the top 6 for every question. The two remaining evidence misses are cross-year questions where one year's passage ranks just outside its 3 slots.
- **Richer chunk text did not help.** Company names and year ends in each header, or LLM-written context (~$10 for 3,685 chunks), each recovered one passage and ranked the evidence for three other questions lower.
- **The slow tail is throttling** by Bedrock, not search. Retrieval without reranking takes 110–160 ms at p50. Rows after row 5 ran while throttled, so their latency is not comparable.

### End to end

All 50 questions, answered by Claude Haiku 4.5. Claude Sonnet 4.6 judges the Ragas metrics (the first four) on the 40 answerable ones.

| Metric | Naive baseline | Current pipeline |
| --- | --- | --- |
| Faithfulness | 0.88 | **0.99** |
| Answer relevancy | 0.71 | **0.94** |
| Context precision | 0.36 | **0.74** |
| Context recall | 0.81 | **0.975** |
| Refusal accuracy (10 unanswerable) | — | **1.00**, with no false refusals |
| Citations valid | — | **0.975** |
| Key facts stated | — | **0.975** |

- The naive baseline ran on 10 Microsoft questions, so it is a reference point, not a like-for-like comparison. Only two of those were unanswerable, too few to compare refusals.
- **Key facts** checks, without a model, that the answer states the expected figures within rounding. It caught the one wrong answer, which gave the growth of Data Center *computing* (162%) for Data Center growth (142%). Faithfulness and the citation check both passed it, because the figure is in the passage.
- **Context precision** is 0.96 for single-fact questions and lower for cross-year (0.22) and cross-company (0.31) ones: by design, the 6 slots are shared between the companies or years compared.

### Regression gate

`eval/check_regression.py` compares a run with `eval/baseline.json` and fails if any of 8 metrics is missing or more than 0.03 below it. Rerunning the same commit moved no metric by more than 0.008. Passing the model one passage instead of six fails 6 of the 8.

Adding the `run-eval` label to a pull request runs this gate in CI: it builds the index from the branch's own code in a temporary database, scores all 50 questions and comments with the result. A run takes about half an hour and a few dollars, so it is started on purpose, not on every push.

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
uv run python -m rag_app.ingest.chunking  # ~3,700 chunks
uv run python -m rag_app.ingest.embed     # embed with Titan V2 (a few minutes, cents)

uv run python -m rag_app.generation.chain "How did AWS sales growth in 2025 compare with 2024?"
uv run python eval/retrieval_metrics.py --retriever hybrid --filters extracted --rerank bedrock:cohere.rerank-v3-5:0
uv run pytest -q                          # set TEST_DATABASE_URL to a scratch DB for integration tests

# The API with the demo page at http://localhost:8000 (API only: docker compose --profile api up --build)
RAG_SITE_DIR=site uv run --env-file .env uvicorn rag_app.api.main:app
curl -N -X POST localhost:8000/v1/ask/stream -H 'content-type: application/json' \
  -d '{"question":"How did Meta'\''s headcount change between 2024 and 2025?"}'
```

Local models instead of Bedrock: `scripts/ollama-serve.sh`, then `--embedder ollama:bge-m3`. See [docs/ollama.md](docs/ollama.md).

## Repository layout

```
src/rag_app/
  naive/pipeline.py      The naive baseline: 512-token chunks, NumPy search, Claude answer
  ingest/                edgar.py (fetch + store), chunking.py (sections), embed.py (vectors)
  providers/             embed.py (Titan V2, Ollama), llm.py (Bedrock, Ollama, OpenAI; streaming)
  retrieval/             filters.py, vector.py (dense), keyword.py (full text), hybrid.py (RRF,
                         per-entity search), rerank.py (Cohere on Bedrock, local bge, Cohere API)
  generation/            prompts.py, citations.py (checks), excerpts.py (evidence
                         shown), chain.py (abstain gate, answer, stream)
  api/                   main.py (FastAPI routes, auth, SSE), store.py (cache, query log)
  telemetry.py           OpenTelemetry spans, request IDs, JSON logs
migrations/              Alembic, hand-written
site/                    The demo page: plain HTML, CSS and JavaScript, no build step
eval/                    dataset.jsonl (golden set), retrieval_metrics.py, run_ragas.py
docs/decisions.md        Every decision with the numbers behind it, newest first
infra/                   Terraform for AWS: see infra/README.md to deploy, sleep and wake
scripts/                 lock_corpus.py, ollama-serve.sh, aws_ingest.py, demo page data
data/corpus.yaml         Locked list of filings with checksums
```

## Design decisions

The main ones. [docs/decisions.md](docs/decisions.md) has all of them, with the tests behind each.

| Decision | Instead of | Why |
| --- | --- | --- |
| **Domain:** 10-K Items 1, 1A and 7 for 10 large companies, FY2023–2025 | A wiki or docs corpus | Public and free, answers are checkable facts, and near-identical wording across years makes retrieval genuinely hard. Item 8 tables are out of scope for v1. XOM was replaced by CVX when its filings could not be resolved. |
| **Locked corpus manifest** with accession numbers and checksums | Downloading "latest" filings | Every eval run sees the same bytes; a changed filing is an error, not a silent drift. |
| **Naive pipeline first**, no framework | Starting with LangChain | Establishes ablation row 1 and makes every later component's value measurable. |
| **Golden set matched by evidence quotes**, not chunk IDs | Labelling gold chunk IDs | One golden set grades any chunking strategy. 50 questions: 28 single-fact, 12 cross-year or cross-company, 10 unanswerable. |
| **Retrieval metrics separate from Ragas** | Judging everything with an LLM | hit@6 and MRR are free, deterministic and fast enough for every commit, and isolate retrieval failures from generation failures. |
| **Judge model differs from answer model** (Sonnet judges Haiku) | Same model for both | A model grades its own output leniently. Refusal accuracy is an exact match, not judged. |
| **Postgres + pgvector** as the single store | Pinecone, Qdrant, Chroma | Chunks, vectors, keyword index, logs, cache and eval runs in one database, on standard RDS. |
| **One vector per (chunk, embedding model)** | One embedding column | Models never mix; Titan and local vectors live side by side, and every query filters on the model. |
| **Section-aware chunking**: Item boundaries, ~800 tokens, 100 overlap, tables whole | Fixed windows | hit@6 0.50 → 0.75 over the naive baseline. Handles real filer quirks (MSFT running headers, AMZN/WMT layout tables, CVX/JPM MD&A outside Item 7). |
| **Header line on every chunk** (`MSFT · FY2025 · Item 1A Risk Factors · <subheading>`) | LLM-written context per chunk (contextual retrieval) | Free and deterministic. Without headers MRR falls from 0.88 to 0.83. LLM context was tested: ~$10 per ingest, MRR 0.85. |
| **Postgres full text for keyword search**: the question's terms OR-ed, ranked with `ts_rank` | BM25 (`pg_search`, `rank-bm25`); `ts_rank_cd` | RRF uses ranks only, and it stays on standard RDS. `ts_rank` beat `ts_rank_cd` (0.54 vs 0.29 hit@6 keyword-only); AND-ed queries matched almost nothing for natural-language questions. |
| **Hybrid search fused with RRF (k = 60)**, equal weights | Dense only; weighted fusion | hit@6 0.75 → 0.82. Tuning weights on 40 questions would be overfitting. |
| **Filter extraction by rules**, one search per (company, year) | An LLM call to extract filters; one combined search | hit@6 0.82 → 0.95. The rules get all 50 tickers right, with no added model call. |
| **Cohere Rerank 3.5 on Bedrock**, one call per question | bge-reranker-v2-m3 in the container; no reranker | hit@6 0.95 → 1.00, MRR 0.73 → 0.88 for ~0.3 s at p50. bge was 6× slower on a Mac GPU, worse on cross-year questions, and needs PyTorch in the image. |
| **Refuse on no passages or by the model**, not on a reranker-score threshold | A score threshold; a separate "answerable?" LLM call | Unanswerable questions scored 0.70–0.77, inside the answerable range (0.62–0.98), so no threshold separates them. The model refuses all 10 unanswerable questions and none of the 40 answerable ones. |
| **Citation checks on every answer** | Trusting the model's citations | Markers to passages that don't exist are removed, uncited figures are flagged, and an answer with no valid citation is refused, so every answer can show its source. |
| **Exact-repeat cache and query log in Postgres** | Redis; a semantic cache | Same database, no new service. The cache key is the normalised question plus the model profile; ingest clears it when the corpus changes. |
| **OpenTelemetry spans per stage, exporter off by default** | Logging timings only | Traces show which stage and which per-entity search was slow. |
| **HNSW** (m=16, ef_construction=64) with `hnsw.iterative_scan` on pgvector 0.8+ | IVFFlat, or no filtering in SQL | Filtered queries still return a full top k. Measured: broad queries use the index in 3–5 ms; selective filters fall back to an exact scan of matching rows. |
| **psycopg 3 (async) everywhere** | asyncpg for the app, psycopg for migrations | One Postgres driver across migrations, ingest and the API; pgvector supports it directly. |
| **Titan Text Embeddings V2** (1,024-d) by default; **bge-m3** locally | `mxbai-embed-large` | Titan needs no API keys on AWS (IAM role). mxbai's 512-token window would truncate ~800-token chunks; bge-m3 takes 8K tokens and has the same 1,024 dimensions. |
| **Pluggable providers** via `"provider:model"` specs | Hard-coded models | Swapping vendors (Bedrock, Ollama; OpenAI, Gemini and Azure OpenAI planned) is a config change plus an eval run. |
| **Storage interface** for raw filings (local folder or S3) | Hard-coded paths | The same ingest code runs on a laptop and on AWS. |
| **Evidence picked by rules**: the sentence or table row that best matches each claim | Asking the model to quote; showing the whole passage | Copied from the filing, so it cannot be invented, and adds no tokens. It picks the labelled sentence for 53 of 54 golden quotes. |
| **CloudFront in front of the page and the API** | Giving visitors the load balancer's address | HTTPS without a custom domain, and one address that survives sleeping and waking. |
| **Sleep by removing the load balancer**, not only the tasks | Scaling the service to zero | Scaling to zero still costs about $24 a month; this costs about $3. |
| **Open demo with a site-wide daily limit** (500 questions) | An API key in the page; AWS WAF | Holds model spend to about $1.75 a day. The count is one SQL upsert, so parallel requests cannot overshoot. |
| **GitHub OIDC with one exact subject** and a permissions boundary | Stored AWS keys; a wildcard subject | No long-lived credentials, and a leaked token cannot widen its own access. |

## Evaluation

- **Golden set** (`eval/dataset.jsonl`): each row has a question, a reference answer, a type, and evidence quotes copied verbatim from the filing. Unanswerable questions were checked against all three years of the company's filings.
- **Retrieval metrics**: `python eval/retrieval_metrics.py --retriever {pgvector,keyword,hybrid,naive} --filters {none,extracted,oracle} [--rerank SPEC] [--no-per-entity] --record`
- **End-to-end**: `python eval/run_ragas.py --dataset eval/dataset.jsonl --out eval/results.json --pipeline rag` (`--no-ragas` for refusal and citation checks only, without the judge)
- **Abstain calibration**: `python -m rag_app.generation.chain --calibrate` prints the top reranker score per golden question.
- **CI**: `ruff`, `mypy`, the migrations and `pytest` against a real Postgres on every push. The regression gate (`eval.yml`) runs when a pull request gets the `run-eval` label.

## Limits

- **Only Items 1, 1A and 7 are indexed** (business, risk factors, management's discussion). Questions that need the full financial statements are refused or answered from the discussion section.
- **The golden set is small.** With 50 questions, one answer moves a metric by 0.02 or more, so small differences between configurations mean little.
- **Citations are checked for existence, not meaning.** An answer whose figure is missing from the passage it cites is flagged in the response, not refused. The highlighted sentence shows where to look.
- **One task serves the demo.** The per-visitor rate limit counts in memory, so running more than one needs a shared store.
