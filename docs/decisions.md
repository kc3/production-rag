# Decision log

Short entries, newest first: what was chosen, what it was weighed against, and the
evidence. Longer rationale for the original design is in the README's
"Design decisions" table.

## 2026-12-16 · Eval gate in CI: started by a label, on an index built from the branch

**Chosen:** adding the `run-eval` label to a pull request scores it on all 50 questions,
comments with the comparison and fails the check on a regression. The job builds the
index from the branch's own code in a temporary Postgres, and removes the label at the
end, so it can be added again after more commits.

- **Its own role.** The job runs code nobody has reviewed yet. `production-rag-eval` can
  call the four models and read the stored filings; it cannot deploy or write anything.
  Forks get no token at all.
- **Locked dependencies** (`uv.lock`), because a different Ragas version can move the
  scores without any change to the pipeline.

**Instead of:**
- *Running on every push that touches the pipeline.* Nobody could forget it, but each run
  takes about half an hour and a few dollars.
- *Using the AWS database.* It would have to be awake, it is not reachable from GitHub,
  and changes to chunking would not be scored.

**Watch:** the check is not required for merging, so a regression can get through if the
label is forgotten. The result belongs to the commit it ran on: a later push is unscored
until the label is added again.

## 2026-12-16 · Start and stop the database with a script, not `aws_rds_instance_state`

**Found:** the first `make wake` failed with "unexpected state 'stopped'". Before changing
anything, the provider's resource (6.75) waits for the database to be available. That
works for stopping one, but a stopped database never becomes available, so it could not
be started. Running it again gives the same error.

**Chosen:** `infra/db_state.sh`, run by Terraform when `awake` changes. It reads the
status, asks RDS to start or stop, and waits. It can be run again from any state.

**Instead of:**
- *Starting the database in the Makefile and the deploy workflow.* Two places to keep in
  step, and `terraform apply` on its own would still fail.

**Watch:** Terraform no longer notices a database started or stopped by hand. The daily
schedule covers the costly case, a database running while the stack sleeps.

## 2026-12-16 · Neighbouring excerpts are shown as one

**Found:** when an answer cites two sentences that follow each other, each was shown with
the other as its context, so the page printed the same text twice.

**Chosen:** merge them into one excerpt with both sentences highlighted. The SEC.gov link
then covers both; checked in Chrome on a saved copy of Amazon's FY2025 filing.

**Instead of:**
- *Dropping the context.* A single sentence often needs the one before it to make sense.

## 2026-12-16 · Filing checksums leave out the script tag SEC.gov adds

**Found:** the first ingest on AWS refused all 30 filings because their checksums had
changed. The filings had not. SEC.gov's web server adds a `<script>` tag just before
`</body>` on every page, and the tag's address changes every few days. The manifest had
locked the tag along with the filing; even the local copies hold two versions of it
(27 and 3 files).

**Chosen:** remove that tag before hashing and storing, and lock the checksums of the
filings without it. Each new checksum was computed from a local copy that still matched
the old one, so the corpus is the same. Copies stored with the tag still verify.

**Instead of:**
- *Skipping the checksum, or locking the new bytes.* The first loses the protection; the
  second breaks again within days.
- *Removing every script tag.* Only this tag, in this place, is ignored, so any other
  change to a filing is still an error.

## 2026-12-16 · Deploy: one manual job on an ARM runner

**Chosen:** one workflow builds the image, applies `infra/`, publishes the page and
checks the live address. It runs on GitHub's ARM runner, free for public repositories,
because the service runs on ARM: the image builds natively instead of under emulation.
Ingest is a separate command (`make ingest`) that runs the API's image as a one-off task.

- **The image tag is the commit SHA**, so what is running is always a known commit. Tags
  are immutable; a rerun for the same commit reuses the image.
- **Ingest runs inside the VPC**, because the database has no public address. It peaked
  at about 200 MB on the largest filing, so the task's 1 GB is enough.

**Instead of:**
- *Separate build and deploy jobs.* Both need the `prod` environment for AWS access, so
  each could ask for its own approval.
- *Deploying on every merge.* A deploy also wakes the stack, which costs money.
- *Ingest as part of the deploy.* Most deploys do not change the corpus or the chunking.

## 2026-12-16 · Show the sentence behind each citation, picked by rules

**Chosen:** each cited passage comes back with the one sentence or table row that best
matches the claim citing it, copied from the filing. The page highlights it, and the
link opens SEC.gov at that sentence, highlighted by the browser (a text fragment).
`generation/excerpts.py` scores every sentence and row by shared figures first, then
words, against the part of the answer in front of the marker.

**Evidence:**
- On the golden set's 54 labelled evidence quotes, given the passage that contains the
  quote, it picks the labelled sentence 53 times; a random sentence, 4 times. The miss
  (msft-005) picks another sentence about the same share repurchases. All 54 are
  sentences, so table rows are not measured.
- The links found and highlighted 21 of 22 sentences in saved copies of 11 filings in
  Chrome. The miss had a space before its full stop; trailing punctuation is now left out.

**Instead of:**
- *Asking the model to quote its evidence.* More output tokens on every answer, and the
  quote would need checking against the passage.
- *Returning the whole passage.* ~800 tokens each; the reader still has to search it.

**Watch:** an excerpt shows where to look, not that the claim is right. If the excerpt
lacks the claim's figure, the passage may lack it too, which is worth noticing.
Table rows have no highlighting link, because their cells do not read as one text.

## 2026-12-16 · Demo page: static files, with recorded answers while asleep

**Chosen:** plain HTML, CSS and JavaScript in `site/`, with no framework or build step,
served from S3 at the same address as the API. A table of all 30 filings marks the ones
read and cited for each answer and links to them on SEC.gov.

- **Recorded answers while the API sleeps.** The example questions then show real
  answers saved by `scripts/record_examples.py`, labelled with their date, so a link
  opened at the wrong time still shows what the system does.
- **Model output is only ever inserted as text**, never as HTML, and the page's
  Content-Security-Policy allows scripts only from its own address.

**Instead of:**
- *Serving the page from the API.* It would disappear whenever the stack sleeps. The API
  can serve it for local work (`RAG_SITE_DIR=site`).
- *A React app.* One form and one answer do not need it, and it adds dependencies to
  audit.

## 2026-12-15 · Open demo: a site-wide daily limit instead of an API key

**Chosen:** the public demo needs no key. A limit of 500 questions per UTC day covers
all visitors together, and each visitor may make 10 requests a minute. At about $0.0035
per question, the daily limit holds model spend to about $1.75 a day. The rate limit
alone, at its default of 30 a minute, would let one script spend about $150 a day.

- **Counted before the models are called, in one SQL upsert** (`daily_usage`), so
  parallel requests cannot overshoot: 50 at once against a limit of 10 let exactly 10
  through. If the count fails, the request does too.
- **Cached answers are not counted.** They cost nothing and keep working at the limit.
- **Visitors are told apart by `CloudFront-Viewer-Address`**, which CloudFront sets
  itself. Behind the load balancer every connection looks the same, and
  `X-Forwarded-For` can be forged. IPv6 visitors count per /64.

**Fixed on the way:** with no keys configured, any `X-API-Key` value got its own rate
limit, so a random one per request avoided it. The limiter also kept every visitor in
memory forever; it now forgets them each minute.

**Instead of:**
- *An API key in the page.* Anyone can read it there, so it limits nothing.
- *AWS WAF rate rules.* At least $6 a month, and they cannot count questions per day or
  leave out cached answers.

## 2026-12-15 · Cost tracking: one tag, one $30 budget, applied before anything runs

**Chosen:** everything is tagged `project = production-rag`, with a $30 monthly budget
filtered on that tag in `infra/bootstrap/`. $30 is about two weeks awake (~$60 a
month) or a sleeping month (~$3) with plenty of room. Alerts at 50%, 80% and 100% of
actual spend and at 100% of forecast.

**Two costs the tag would have missed:**
- *Fargate.* ECS bills the task and does not copy the service's tags to it by default.
  `propagate_tags = "SERVICE"` does.
- *Bedrock.* Calls have no resource to tag. AWS attributes them to the calling role's
  tags, shown separately as `iamPrincipal/project`, so they are outside this budget.

**Instead of:**
- *The budget in `infra/`.* It would be created by the same deploy that starts the
  spending, and deleted with the stack.
- *A budget for an always-on month (~$65).* It would not warn when the stack was left
  awake by mistake, which is the likely way to overspend.

## 2026-12-15 · Sleeping removes the load balancer, not just the tasks

**Chosen:** one Terraform variable, `awake`. When false, the load balancer and the ECS
service are deleted and the database is stopped. CloudFront stays in front with the
demo page in S3, so the address never changes.

**Evidence** (us-east-1 list prices, per month): awake about $56–62. With only the
service scaled to zero and the database stopped, the load balancer ($16) and its two
public addresses ($7) would still cost about $24. Removing them leaves about $3.

**Instead of:**
- *Scaling to zero from a script.* Terraform would see the change as drift and undo it
  on the next deploy.
- *Giving visitors the load balancer's address.* It changes on every wake, and HTTPS
  on it needs a custom domain. CloudFront provides both a fixed address and HTTPS.
- *A CloudFront private (VPC) origin.* It would save two addresses ($7) and hide the
  load balancer, but it must be recreated on every wake. The load balancer accepts
  traffic only from CloudFront's address ranges instead.

**Watch:** traffic between CloudFront and the load balancer is plain HTTP. Questions
about public filings are not sensitive; a custom domain with a certificate fixes it.
RDS restarts a stopped instance after 7 days, so a daily schedule stops it again.

## 2026-12-15 · Database password: write-only, injected as `PGPASSWORD`

**Chosen:** Terraform generates the password with an ephemeral resource and passes it
through write-only arguments, so it exists only in Secrets Manager, not in the state
or the plan. ECS injects it as `PGPASSWORD`, with `DATABASE_URL=postgresql://`; libpq
fills in the rest. Checked with psycopg, the async pool and SQLAlchemy (as Alembic uses
it) and a password containing `@`, `/` and `:`.

**Instead of:**
- *RDS-managed password.* RDS rotates it every 7 days, and ECS reads secrets only when
  a task starts, so the API would lose the database until a restart.
- *A full connection string as the secret.* Needs URL-escaping and a copy of the host,
  and puts the password anywhere the URL is printed.

**Migrations run in a container that must finish before the API starts.** The API's
connection pool registers the `vector` type and fails on a database without it.

## 2026-12-15 · Bootstrap stack: ECR included, exact OIDC subject, bounded deploy role

**Chosen:** `infra/bootstrap/` holds what a deploy needs before it can run: the state
bucket, the ECR repository and the deploy role. An administrator applies it by hand;
`infra/` is applied by the deploy role.

- **The trust policy matches one exact subject with GitHub's numeric IDs**
  (`repo:kc3@3487529/production-rag@1451708407:environment:prod`). GitHub uses this
  format for repositories created after 15 July 2026, and this one was created on
  9 November. The name-only form would never match.
- **Roles the deploy role creates must carry a permissions boundary** and be named
  `production-rag-app-*`. It cannot edit itself or the boundary.
- **GitHub's OIDC provider is looked up, not managed.** An account can hold only one
  and other projects use it, so destroying this stack must not remove it.
- **State locking uses S3** (`use_lockfile`), so there is no DynamoDB table.

**Instead of:**
- *ECR in `infra/`.* The deploy pushes an image before it applies `infra/`, and the
  ECS service needs an image that exists, so the first deploy could not finish.
- *AdministratorAccess on the deploy role.* Simpler, but a leaked token would own the
  account. EC2, ECS, ELB and RDS are still allowed service-wide within us-east-1,
  with starting EC2 instances denied, and CloudFront is allowed account-wide.
- *A wildcard subject (`repo:kc3*/production-rag*:*`).* Accepts both formats, and also
  any branch, pull request or similarly named repository.

## 2026-12-15 · Production image: runtime dependencies from the lockfile only

**Chosen:** a two-stage `Dockerfile` that installs `uv.lock` without extras and runs
as a non-root user. The image serves the API and runs migrations and ingest. The
three LangChain packages moved to the `dev` extra: only `eval/run_ragas.py` and one
test import them.

**Evidence** (Linux arm64, installed packages and virtualenv size):

| | Packages | Size |
| --- | --- | --- |
| Before: runtime + `dev` | 137 | 807 MB |
| **Runtime only, locked** | **72** | **241 MB** |

**Instead of:**
- *One image for the API and evaluation.* Evals run from a checkout, locally and in
  CI, so the service would carry Ragas, pytest and their dependencies for nothing.
- *`pip install` from `pyproject.toml`.* Most dependencies there have no version, so
  two builds of one commit could ship different code.

## 2026-12-15 · Keep v1 chunk headers; header v2 and contextual retrieval not adopted

**Test:** three variants of the same chunks (identical boundaries, 3,685 chunks),
each re-embedded with Titan V2 and run through the current pipeline (row 5:
hybrid, extracted filters, per entity, Cohere rerank) on the 40 answerable questions.

| Chunk text | hit@6 | MRR@20 | Evidence recall@6 | Questions ranked lower / higher than v1 |
| --- | --- | --- | --- | --- |
| No header line (`section-800-nohdr`) | 1.00 | 0.83 | 0.97 | 7 / 2 |
| **v1 header** (`MSFT · FY2025 · Item 7 MD&A · heading`, current) | **1.00** | **0.88** | **0.97** | — |
| v2 header (`Microsoft (MSFT) · fiscal year 2025, ended June 30, 2025 · ...`) | 1.00 | 0.86 | 0.99 | 3 / 1 |
| v1 header + LLM context (`section-800-ctx`) | 1.00 | 0.85 | 0.99 | 3 / 0 |

- **Headers still earn their place** after filters and reranking: without them,
  7 questions rank their evidence lower (msft-008 and meta-004 from 1 to 3).
- **v2 and context fix the same one question.** Both recover googl-002's FY2024
  passage (evidence recall 0.5 → 1.0), the last cross-year miss. Both also push
  nvda-001, amzn-002 and cmp-002 from rank 1 or 2 down one or two places. On 40
  questions that is a wash, and MRR is lower.
- **Contextual retrieval cost ~$10** (3,685 Claude Haiku 4.5 calls with prompt
  caching, a ~16k-token window of the section per call) and needs an LLM call for
  every chunk on every re-ingest. Contexts were sensible ("This chunk from
  Apple's fiscal 2023 Form 10-K Item 7 ... fiscal year 2023 contained 53 weeks").
  The extra text adds little that the header, the filters and the reranker do not
  already supply for this corpus, where every chunk's company, year and Item are
  known from metadata.

**Chosen:** keep `section-800` (v1 headers). Both variants stay as chunker options
(`--header v2`, `--context`) and ablation rows (`5-h2`, `5-ctx`). Revisit
contextual retrieval if the corpus grows to documents whose chunks lack this
metadata, or if a larger golden set shows a consistent recall gain.

**Latency in the ablation table:** the optional rows ran straight after row 5 and
were throttled (40–58 Cohere retries each against 15 for row 5), so their 2.2–2.5 s
p50 says nothing about the variants. The table now shows a rerank-retries column,
and `ablation.py run` pauses 60 s between reranking configs by default.

## 2026-12-15 · Gate proven with top-k = 1; answer rate added to the gate

**Test:** a branch that sets `TOP_K = 1` (one passage to the LLM instead of 6),
evaluated on all 50 questions and compared with the baseline. Closed unmerged.

| Metric | Baseline | Rerun, same commit | Top-k = 1 |
| --- | --- | --- | --- |
| Faithfulness | 0.988 | 0.988 | 0.850 ❌ |
| Answer relevancy | 0.944 | 0.946 | 0.620 ❌ |
| Context precision | 0.742 | 0.735 | 0.650 ❌ |
| Context recall | 0.975 | 0.975 | 0.704 ❌ |
| Refusal accuracy | 1.000 | 1.000 | 1.000 |
| Citations valid | 0.975 | 0.975 | 1.000 |
| Key facts | 0.975 | 0.975 | 0.650 ❌ |
| Answer rate (new) | — | 1.000 | 0.650 ❌ |

- **Noise:** rerunning the baseline commit moved no metric by more than 0.008, so
  the 0.03 tolerance sits well above judge noise and needs no per-metric values.
- **What top-k 1 breaks:** the model refused 14 of 40 answerable questions: all 9
  cross-year, all 3 cross-company (one passage covers one company or year) and 2
  single-fact ones whose answer spans two passages. It never answered half a
  comparison; every key-fact miss is a refusal.
- **Two metrics improve or hold when the pipeline gets worse.** Refusal accuracy
  stays 1.00 (refusing more is never penalised on unanswerable questions), and
  citations valid rises to 1.00 because it is measured only over answered
  questions. Neither can catch a pipeline that refuses too much.

**Chosen:** add `answer_rate` (share of answerable questions not refused,
baseline 1.00) to the gate. It is the counterpart of refusal accuracy: together
they fail both "refuses everything" and "answers everything". Before, false
refusals were only printed, because the gate assumes higher is better; as a rate
of answered questions it fits that rule. In this test key facts caught the
regression too, but only because every miss was a refusal; answer rate names the
failure directly.

The rerun and top-k results above were computed before `answer_rate` existed;
its values were derived from the same runs' per-question refusals.

## 2026-12-15 · Regression gate: every baseline metric, missing fails, tolerance 0.03

**Chosen:** `eval/check_regression.py` gates every metric in `eval/baseline.json`
(faithfulness, answer relevancy, context precision, context recall, refusal
accuracy, citations valid, key facts). A metric fails when it is missing from the
results, is not a number (a crashed judge writes NaN or null), or is more than 0.03
below its baseline. It writes a Markdown table (`--markdown`, and the GitHub job
summary) for the PR comment. Result metrics outside the baseline, such as Ragas
answer correctness, are listed and not gated.

**Instead of:**
- *Defaulting a missing metric to 0 and comparing.* The old script did this and
  printed the comparison, but a metric that the run stopped producing is a broken
  eval, and the message should say so rather than show a drop to 0.
- *Tolerance 0.05.* On 40 answerable questions one question moves a rate by 0.025,
  so 0.05 let two questions regress unnoticed. 0.03 lets one through, which absorbs
  a single flaky judge call, and fails on two.
- *Gating answer correctness.* Not reliable enough to gate (see the Ragas
  re-baseline entry); key facts is the correctness gate.

**Watch:** the tolerance assumes judge noise below one question per metric. Two
runs of the same commit will show whether answer relevancy and context precision,
the judge-heavy metrics, stay inside 0.03; if not, those two get a per-metric
tolerance instead of a looser global one.

**Also:** CI runs mypy on `src/` (default strictness; stubs missing for boto3,
botocore and the optional local reranker are ignored). It found one type error:
the CLI built `"Refused: " + reason` where `reason` is typed `str | None`.

## 2026-12-09 · Ragas re-baseline; correctness gated by key facts, not Ragas answer correctness

**Chosen:** `eval/baseline.json` replaced (it held the Week 1 naive pipeline on 10
MSFT questions) with the current pipeline on all 50 questions, judged by Claude
Sonnet 4.6 on Bedrock. Answer correctness is gated by a deterministic check,
`key_facts`: each answerable golden row lists the figures or phrases that answer
its question ("142%", "$57.0 billion", "July 2025"), and the answer must state each
one. Figures match by kind (percent, dollars, count) within the fact's own rounding
("$58.5 billion" accepts "$58.471 billion"; "~37,000" allows 2%). Ragas answer
correctness is still reported, not gated.

**Evidence** (40 answerable + 10 unanswerable, commit `f81374a`):

| Metric | Week 1 baseline (10 MSFT, naive) | Now (50, current pipeline) |
| --- | --- | --- |
| Faithfulness | 0.88 | 0.99 |
| Answer relevancy | 0.71 | 0.94 |
| Context precision | 0.36 | 0.74 |
| Context recall | 0.81 | 0.975 |
| Refusal accuracy | 0.00 | 1.00 |
| Citations valid | — | 0.975 |
| Key facts | — | 0.975 (39/40; nvda-003 misses "142%") |
| Ragas answer correctness (not gated) | — | 0.79 |

By type, context precision is 0.96 for single-fact questions but 0.22 cross-year
and 0.31 cross-company: the interleave fills the 6 slots with chunks from each
entity, and the judge marks the ones that do not hold the evidence as irrelevant,
including some at rank 1. That is the per-entity design working as intended, so
read precision by type.

**Why not Ragas answer correctness** (`FactualCorrectness`, recall mode):
- *It missed the one wrong answer.* nvda-003 says Data Center revenue grew 162%
  (the computing line) instead of 142%, and scored 0.80: one wrong claim out of
  the reference's five, the other four (Hopper, LLMs, ...) being right.
- *It failed correct answers.* nvda-002 scored 0.0 for omitting a figure the
  question did not ask for. jnj-001 scored 0.0 for giving both J&J figures the
  filing reports (138,200 FTE positions, 140,800 employees); the golden answer
  only had the first. msft-003, meta-001, wmt-003 and jpm-001 scored 0.4–0.5 for
  leaving out context the reference added ("driven by demand", "up 6%", ROE).
- A gate on it would fail on judge noise and pass the real error. The key-fact
  check finds exactly nvda-003 on the same 40 answers, costs nothing, and does
  not vary between runs.

**Golden set fix:** jnj-001's ground truth now gives both figures, and its key
fact accepts either.

**Judge failures:** 3 of 200 Ragas scores came back empty (answer relevancy on
msft-007, googl-001, nvda-003); means exclude them. With 4 judge workers there
was no throttling warning.

## 2026-12-08 · One rerank call per question, not one per entity

**Chosen:** for questions naming several companies or years,
`RerankingRetriever.search_entities` fetches every entity's 20 candidates
concurrently, scores them all in one Cohere call, and takes each entity's top
chunks from its own candidates before the interleave. Cohere scores each
(question, chunk) pair independently, so the scores and the selection are the
same as one call per entity, and each entity keeps its slots. `search_per_entity`
detects a reranking retriever, so no caller changed. `--no-batch-rerank` keeps the
old behaviour for comparison. The Bedrock client now counts botocore retries
(`rag.rerank_retries` on the span, `rerank_call_ms.retries` in eval runs).

**Evidence** (40 answerable questions, run 4 minutes apart so one run's throttling
does not leak into the other):

| | One call per entity | **One call per question** |
| --- | --- | --- |
| hit@6 / MRR@20 / evidence recall@6 | 1.00 / 0.88 / 0.975 | 1.00 / 0.88 / 0.975 (identical per question) |
| Rerank calls | 55 | **40** |
| Retries (throttled attempts) | 35 | **12** |
| Rerank call p50 / p95 | 401 / 6,171 ms | **320 / 2,992 ms** |
| Retrieval p50 / p95 | 541 / 7,344 ms | **496 / 3,189 ms** |

The retry counts confirm the tail was Bedrock throttling: 35 retries across 55
calls before, 12 across 40 after. p95 more than halves.

**Instead of:**
- *Fewer candidates (depth 10).* Lost a passage and did not address the cause.
- *Rate limiting in the client.* botocore's adaptive mode already backs off;
  sending fewer requests is the fix that needs no tuning.

**Still open:** 12 retries remain when the eval sends questions back to back,
far faster than real traffic. Check the Bedrock quota for Cohere Rerank
requests per minute before deciding whether production needs more; real
latency will show in the request spans once the service is deployed.

## 2026-12-08 · Ablation runner; rerank latency tail is throttling, keep depth 20

**Chosen:** `eval/ablation.py` runs every retrieval config on the golden set,
records each in `eval_runs` (tagged with its row key and a shared `run_group`),
and regenerates the README table between the `ablation` markers from those rows.
The README numbers are never typed by hand. Each config is a set of
`retrieval_metrics.py` flags; optional rows (`5-d10`, `4-bge`, `5-h2`, `5-ctx`)
run with `--with`. Every rerank call is now timed (`rerank_call_ms`).

**Evidence** (40 answerable of 50, commit `a5e2d2b`; hit@6 / MRR@20 / evidence
recall@6, retrieval latency p50 / p95):

| # | Setup | Result | Latency (ms) |
| --- | --- | --- | --- |
| 1 | Naive | 0.50 / 0.29 / 0.42 | — |
| 1b | Section-800, dense | 0.75 / 0.58 / 0.72 | 163 / 205 |
| — | 1b + oracle filters, one search | 0.90 / 0.74 / 0.86 | 162 / 208 |
| 2 | Keyword only | 0.62 / 0.44 / 0.57 | 5 / 18 |
| 3 | Hybrid | 0.82 / 0.59 / 0.78 | 161 / 212 |
| 4 | + extracted filters, per entity | 0.95 / 0.73 / 0.93 | 160 / 217 |
| 5 | + Cohere Rerank 3.5, depth 20 | **1.00 / 0.88 / 0.97** | 505 / 6,025 |
| — | 5 with depth 10 | 1.00 / 0.89 / 0.96 | 2,508 / 6,429 |

Same ordering as on 30 questions, each row a few points lower: the new questions
are harder (more FY2023/2024, more cross-year).

**Where the latency tail comes from:** without reranking, retrieval is flat
(p95 217 ms). With it, 55 rerank calls for 40 questions had a p50 of 593 ms and
a p95 of 4,981 ms. The depth-10 row sent half as many documents per call, yet
its calls were 4× slower at p50 (2,347 ms): it ran straight after row 5, so it
was being throttled, not doing more work. The client retries with botocore's
`adaptive` mode, which also sleeps before sending once it has seen throttling,
so slow calls show up as latency, not errors.

**Instead of:**
- *Depth 10 as the default.* Recall fell by one passage (0.975 → 0.9625:
  loses meta-002's and cmp-003's second passage, gains googl-002's), and its
  latency was measured under throttling, so there is no evidence it is faster.
  Depth stays 20.

**Next:** one rerank call per question instead of one per entity (score every
entity's candidates together, then split them back by entity before the
interleave, so the per-entity guarantee holds). That cuts calls from 55 to 40 and
removes the concurrent burst on multi-entity questions. Record `RetryAttempts`
from the response metadata on the rerank span to confirm throttling, and check
the Bedrock service quota for Cohere Rerank.

## 2026-12-08 · Reranker-score abstain threshold stays unset on 50 questions

**Evidence** (`--calibrate`, top Cohere score per question): answerable 0.62–0.98,
unanswerable 0.47–0.77 (2 more refused with no passages). The lowest answerable
scores are the three cross-company questions (0.62, 0.66, 0.69): each candidate
matches only one of the two companies named, so their scores run low by design.
A threshold below 0.6167 would refuse 2 of 8 unanswerable questions without an
LLM call (amzn-004 0.47, googl-003 0.51), with a margin of 0.11 to the nearest
answerable question.

**Chosen:** no threshold. The model already refuses all 10 unanswerable
questions, so a threshold would only save one LLM call (~0.7 s, ~$0.002) on a
quarter of them, while any cross-company question scoring a little lower would
be refused wrongly. A threshold for single-entity questions only (answerable
minimum 0.76) would sit 0.01 above msft-009 (0.77): tuning to the golden set.
Revisit with real traffic in `query_log`.

## 2026-12-07 · Golden set grown to 50 questions (40 answerable, 10 unanswerable)

**Chosen:** 20 new questions aimed at the set's gaps: J&J, Chevron, JPM and
Walmart had 1–2 questions each, FY2023/2024 had 9 of 30, and there was one
cross-company question. Now 28 single-fact, 9 cross-year, 3 cross-company, 10
unanswerable. Every evidence quote was checked against the filing text and the
section chunker. The 4 new unanswerable questions name a company and year in the
corpus and ask for a fact the filing does not disclose (Prime members, H100 units,
YouTube subscribers, employees added through Hess), so only the model can refuse
them; the "no passages" gate cannot.

**Evidence** (current pipeline: hybrid, extracted filters, per entity, Cohere Rerank 3.5):

| | 24 answerable (Week 3) | 40 answerable |
| --- | --- | --- |
| hit@6 | 1.00 | 1.00 |
| MRR@20 | 0.90 | 0.88 |
| Evidence recall@6 | 0.98 | 0.98 (0.975) |
| Refusal accuracy | 1.00 (6) | 1.00 (10) |
| False refusals | 0 | 0 |
| Citations valid | ~1.0 | 0.975 |
| Retrieval latency p50 / p95 | 528 / 2,145 ms | 564 / 6,063 ms (620 / 7,783 on a first run) |

What the larger set found:
- **A wrong answer that passes every check (nvda-003).** Asked for Data Center
  revenue growth (142%), the model gave 162%, the growth of Data Center
  *computing*, from the same paragraph. The number is in the cited passage, so
  the citation check passes. Only a correctness metric against the ground truth
  catches this: the reason for the Ragas re-baseline (task 3).
- **A derived number without shown arithmetic (aapl-006).** "An increase of
  approximately 5,000" with no "166,000 - 161,000" and no citation, so the
  sentence is flagged as uncited. Left strict: a flagged sentence is the safe failure.
- **Cross-year evidence misses:** googl-002 (as before) and jpm-004, where the
  FY2024 headline sentence is not in that year's 3 slots. The answer is still
  right, using the 2024 column of the FY2025 filing's table.
- **Multi-entity latency:** retrieval for 2–3 entity questions takes 3.5–5.4 s
  (aapl-006 searches 3 years), against ~0.45 s for one entity. The cost grows
  with the number of entities, not the size of the set; likely rerank calls
  throttled or retried. Measure with the per-stage spans before changing anything.
- **MRR understates cross-year ranking.** The interleave puts the first entity's
  top chunk at rank 1, so a question whose first evidence belongs to the second
  entity scores rank 2 (MRR 0.5) even when both are at the top of their own
  searches. Read cross-year results by evidence recall, not MRR.

**Labelling fix:** cmp-003 first used a table row (`| Google Cloud | 43,229 |
58,705 |`) as evidence; the filing also says it in prose ("an increase in
Google Cloud revenues of $15.5 billion, or 36%"), which is what the model
retrieved and cited. The evidence now quotes the prose, and cmp-003's evidence
recall goes from 0.5 to 1.0.

**Filter extraction:** tickers exact 50/50. Years differ from labels for 9 by
design: 5 name no year, 2 name years outside the corpus, jnj-002 names 2024 as
the comparison year, and aapl-006's "from 2023 to 2025" is read as a range.

## 2026-12-07 · Telemetry: OpenTelemetry spans per stage, exporter off by default

**Chosen:** `rag_app.telemetry` creates one trace per request with a span per
stage (cache lookup, retrieval per entity with dense/keyword/embed children,
rerank, generation, query-log write). Generation spans follow the OpenTelemetry
GenAI conventions (`gen_ai.request.model`, `gen_ai.usage.input_tokens`, ...) and
record time to first token when streaming. The SDK is always installed, so every
log line carries a trace ID, but the exporter is `none` until Project 3 sets
`RAG_OTEL_EXPORTER=otlp` and points it at Langfuse or an ADOT collector: a
config change, no code change.

Same task, filling gaps in the API task: routes moved under `/v1`; `/healthz`
(liveness, no dependencies) split from `/readyz` (database check, for the ALB
and the deploy smoke test); `X-API-Key` auth from `RAG_API_KEYS`; a per-key
rate limit; request IDs from a middleware, kept from a valid incoming
`X-Request-ID` and used for the trace, the `query_log` row and every log line;
JSON logs with `LOG_FORMAT=json`.

**Instead of:**
- *`opentelemetry-instrumentation-fastapi`.* A beta package (0.x, versioned in
  lockstep with the SDK) for one server span. A 60-line ASGI middleware gives
  the same span plus the request ID, and times streamed responses to their last
  byte. Recent FastAPI versions also emit their own spans; both appear in the trace.
- *Logging timings only (`query_log`).* The table has the numbers per request
  but not their nesting: which of four per-entity searches was slow, or whether
  the embed call or the SQL was. Traces answer that; the table stays for SQL
  analysis and cost.
- *Rate limiting at the ALB or with Redis.* One Fargate task in Phase 1, so an
  in-process counter is exact. Revisit when the service runs more than one task.

## 2026-12-07 · Abstain by retrieval result and by the model, not by reranker score

**Chosen:** the pipeline refuses ("Not found in the filings.") in four places:
no passages retrieved (a year outside the corpus, so no LLM call); the model
replies with the exact refusal, as the prompt requires when the passages lack
the specific fact; or the answer has no valid citation. The fourth, a minimum
reranker score (`RAG_MIN_RERANK_SCORE`), is built but left unset.

**Evidence** (all 30 golden questions, Cohere-reranked hybrid, Claude Haiku 4.5):

| | Result |
| --- | --- |
| Refusal accuracy (6 unanswerable) | **1.00** (0.00 for the Week 1 baseline): 2 by no passages, 4 by the model |
| False refusals (24 answerable) | **0** |
| Citations valid (24 answered) | 0.92 before the fix below, 1.00 expected after |
| Latency per question | retrieve ~430 ms p50, generate ~950 ms p50 |

Top reranker score per question (`python -m rag_app.generation.chain --calibrate`):
answerable 0.62–0.98, unanswerable 0.70–0.77. The ranges overlap, so no
threshold refuses any unanswerable question without also refusing answerable
ones (cmp-001 0.62, amzn-002 0.76, msft-008 0.77). The unanswerable questions
retrieve the right section (Microsoft's headcount passage for "employees in
India"); the passage is relevant but lacks the specific figure, and only reading
it tells you that.

**Instead of:**
- *A score threshold.* Would refuse 3 answerable questions before it caught a
  single unanswerable one. Kept available for traffic with clearer misses.
- *A separate "is this answerable?" LLM call.* Doubles LLM calls for a job the
  answer call already does at 6/6.

**Citation check fix:** both invalid answers (googl-002, cmp-001) were the
model doing what rule 4 asks, showing a calculation ("166,000 - 36,000 =
130,000") in a sentence without a citation. A sentence with shown arithmetic now
needs no citation; its inputs must appear in a passage the answer cites, and
its result is not checked.

## 2026-12-07 · Rerank with Cohere Rerank 3.5 on Bedrock; bge-reranker-v2-m3 for local only

**Chosen:** hybrid retrieval returns 20 candidates per (company, year) search;
Cohere Rerank 3.5 (`bedrock:cohere.rerank-v3-5:0`) reorders each search's
candidates before the per-entity interleave, and the top 6 go to the LLM. It is
the default `RAG_RERANKER`: IAM auth, no API key, and nothing to host on Fargate.

**Evidence** (24 answerable golden questions, Titan V2, section-800, hybrid with
extracted filters and one search per entity; hit@6 / MRR@20 / evidence recall@6,
latency per question on a MacBook against us-east-1):

| Reranker | All questions | Cross-year (n=5) | Single-fact (n=18) MRR | p50 / p95 |
| --- | --- | --- | --- | --- |
| None | 0.96 / 0.79 / 0.96 | 0.80 / 0.65 / 0.80 | 0.81 | — |
| **Cohere Rerank 3.5 (Bedrock)** | **1.00 / 0.90 / 0.98** | **1.00 / 0.77 / 0.90** | 0.93 | 528 / 2,145 ms |
| bge-reranker-v2-m3 (local, Apple GPU) | 0.96 / 0.85 / 0.96 | 0.80 / 0.54 / 0.80 | **0.97** | 3,209 / 8,346 ms |

- Cohere fixes meta-002, the last miss: every question now has evidence in the
  top 6, and MRR rises 0.79 → 0.90.
- bge ranks single-fact questions slightly better (0.97 vs 0.93 MRR, about one
  question's rank), but it makes cross-year questions worse than no reranking
  (MRR 0.65 → 0.54, meta-002 still missed, cmp-001 drops to rank 3), and it is
  6× slower at p50 on a Mac GPU. On a Fargate CPU it would be slower still.
- Reranking runs inside each entity's search, so the per-entity guarantee holds:
  a year's evidence can move up within its own slots but cannot be pushed out.

**Instead of:**
- *No reranker.* Leaves meta-002 out of the top 6 and the right chunk at #1 for
  only about two thirds of questions.
- *bge-reranker-v2-m3 in production.* Worse on comparison questions and too slow
  without a GPU; hosting a GPU for it would cost more than Cohere's per-query
  price (~$2 per 1,000 queries) at this traffic. Kept as `local:` for offline
  work and the Project 2 local-model comparison.
- *Cohere's own API.* Same model, but needs a key in Secrets Manager and traffic
  leaving AWS. Kept as `cohere:` for running outside AWS.

**Packaging (added after the first Docker build):** `sentence-transformers` is an
optional extra (`local`), not a core dependency. On Linux, pip resolves it to
PyTorch with CUDA, several GB of NVIDIA libraries that filled Docker Desktop's
disk. The API image never runs the local reranker, so it no longer installs it.

**Watch:** p95 of 2.1 s comes from multi-entity questions (one rerank call per
entity) and cold calls. Week 4's ablation adds a depth-10 row; if recall holds,
fewer candidates per search cuts that tail. Telemetry will show the real split
between retrieval and reranking.

## 2026-12-06 · Filter extraction by rules, plus one search per entity

**Chosen:** `rag_app.retrieval.filters` extracts tickers (names, products such as AWS,
Azure and iPhone, and tickers) and fiscal years ("fiscal year 2025", "FY25", dates,
ranges such as "from 2023 to 2025") with regular expressions. Nothing mentioned
means no filter. When a question names 2–4 (company, year) pairs, one filtered
search runs per pair and the results are interleaved, so each gets a top slot.

**Evidence:** on all 30 golden questions, tickers are exact 30/30. Years are exact
24/30; the other 6 are 4 questions that name no year (no filter, by design) and 2
about years outside the corpus (2027, 2028), kept so retrieval returns nothing and
the abstain gate can refuse. No wrong filters.

**Result** (24 answerable golden questions, Titan V2, section-800, hybrid;
hit@6 / MRR@20 / evidence recall@6):

| Filters | All questions | Cross-year (n=5) hit@6 |
| --- | --- | --- |
| None | 0.88 / 0.69 / 0.82 | — |
| Oracle, one search | 0.92 / 0.81 / 0.92 | — |
| Extracted, one search | 0.92 / 0.78 / 0.92 | 0.60 |
| **Extracted, one search per entity** | **0.96 / 0.79 / 0.96** | **0.80** |

- Extraction loses nothing against perfect labels: same hit@6 and evidence recall
  as oracle filters. The lower MRR (0.78 vs 0.81) comes from the 4 questions that
  name no year, where oracle labels still pin a year and extraction rightly doesn't.
- One search per entity fixed msft-008 and beats oracle filters on hit@6. Single-fact
  questions are unchanged (18/18, same MRR), so it costs nothing with one entity.
  It is on by default.
- Remaining miss: meta-002. Its evidence is in the top 20, but with 3 slots per year
  the right chunk for one year ranks below 3. That is a ranking problem, so the
  reranker is the fix, not more filter logic.

**Instead of:**
- *An LLM call (Claude Haiku, structured output)*, as the original design assumed.
  It adds latency and cost per question and is non-deterministic, for no measured
  gain: the rules make no errors on the golden set. Revisit if real traffic shows
  phrasings the rules miss.
- *One combined search for multi-entity questions.* Whichever company or year
  matches the wording better takes most of the top 6; cmp-001 had evidence recall
  0.5 even with perfect filters.

**Known limitation:** a calendar date maps to its calendar year, not the company's
fiscal year ("December 31, 2024" for Walmart should be FY2025). Fix if needed with a
lookup against `documents.period_end`.

## 2026-12-06 · Keep hybrid retrieval as the candidate generator, despite an oracle-filter dip

**Chosen:** hybrid (dense + keyword, RRF) produces the 20 candidates; the reranker
(next) picks the final 6. RRF weights stay equal.

**Evidence** (24 answerable golden questions, Titan V2, section-800 chunks;
hit@6 / MRR@20 / evidence recall@6):

| Retriever | No filters | Oracle ticker/year filters |
| --- | --- | --- |
| Dense | 0.83 / 0.62 / 0.81 | 0.96 / 0.79 / 0.94 |
| Keyword | 0.63 / 0.51 / 0.58 | 0.83 / 0.61 / 0.79 |
| Hybrid | 0.88 / 0.69 / 0.82 | 0.92 / 0.81 / 0.92 |

- **Wins:** exact-term questions. msft-002 and wmt-001 rank 8 → 1, jpm-001 goes from
  outside the top 20 to rank 4, msft-006 12 → 4. Hybrid has evidence in the top 20
  for 24/24 questions (dense: 23/24), which is what a reranker needs.
- **Losses:** where keyword search finds nothing relevant, its noise still scores.
  A chunk at dense #1 only gets 1/61 ≈ 0.016, while one at keyword #1 + dense #20
  gets ≈ 0.029. msft-003 1 → 7, nvda-001 5 → 10, aapl-002 1 → 5. With oracle filters,
  cross-year questions lose a year's evidence (msft-008, meta-002), because keyword
  favours one year's wording.

**Instead of:**
- *Dense only.* Loses the exact-term wins and jpm-001 entirely.
- *Weighting RRF toward dense.* Might recover the four losses on paper, but tuning a
  weight on 24 questions is overfitting.

**Expected fixes:** the cross-encoder reranker reads question and chunk together
(should restore msft-003 / nvda-001); one filtered search per year or company
(task 1b) guarantees each year's evidence a slot. Revisit RRF weighting only if
both still leave a measurable gap.

## 2026-12-06 · Keyword search: Postgres full text with `ts_rank`, OR-ed query terms

**Chosen:** keyword search over the generated `chunks.tsv` column. The question's
stemmed, non-stop-word lexemes are OR-ed into one `tsquery`, and matches are
ranked with `ts_rank`.

**Instead of:**
- *BM25* (`pg_search` / ParadeDB, or `rank-bm25` in memory). True BM25 weights rare
  terms (IDF), but `pg_search` is not available on standard RDS, and an in-memory
  index is rebuilt in every container and cannot be shared across ECS tasks.
  Hybrid retrieval fuses by rank (RRF), so the keyword side only has to rank
  exact-term matches well, not produce calibrated scores.
- *`websearch_to_tsquery` / `plainto_tsquery`*. Both AND every word, so a
  natural-language question ("What was Meta's headcount at the end of 2025?")
  matches almost no chunk.
- *`ts_rank_cd`* (cover density). Measured on the 24 answerable golden questions
  (approximate local chunking): hit@6 0.29 vs 0.54 for `ts_rank` without filters,
  0.67 vs 0.79 with oracle filters. Cover density rewards query words that sit
  close together, which suits short phrase queries, not a long OR of scattered
  words. Length-normalised variants were no better.

**Revisit if:** eval shows keyword recall is the bottleneck in hybrid retrieval;
then try `pg_search` on self-managed Postgres, or an external BM25 index.

## 2026-12-06 · Fusion: Reciprocal Rank Fusion, k = 60

**Chosen:** RRF over the dense and keyword top-20 lists, score = Σ 1/(60 + rank).

**Instead of:** a weighted sum of normalised scores, which needs cosine similarity
and full-text scores on one scale and a weight to tune on 24 questions (an
overfitting risk). k = 60 is the value from Cormack et al. (2009); not tuned.
