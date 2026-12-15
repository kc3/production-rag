"""Score the RAG pipeline on the golden set and write aggregate metrics.

Usage:
    python eval/run_ragas.py --dataset eval/dataset.jsonl --out eval/results.json
    python eval/run_ragas.py ... --pipeline rag              # Week 3 pipeline (generation/chain.py)
    python eval/run_ragas.py ... --pipeline rag --no-ragas   # refusals and citations only, no judge
    python eval/run_ragas.py ... --pipeline rag --record     # also store the run in eval_runs

Each dataset line has at least {"question", "ground_truth"}; golden rows also
carry "type" (single_fact | cross_year | unanswerable) and evidence quotes.
Placeholder rows (question or ground_truth equal to "...") are skipped.

Scoring:
  - Answerable rows: Ragas faithfulness, answer relevancy, context precision,
    context recall and answer correctness, judged by a Claude model on Bedrock
    (RAG_JUDGE_MODEL). Answer correctness is Ragas FactualCorrectness in recall
    mode: the share of the ground truth's claims that the answer supports. It is
    the only metric that compares the answer with the ground truth, so it catches a
    figure that is in the passages but answers a different question (faithfulness
    and the citation check both pass those). Recall, not F1: answers may add true
    details from the filing that the short ground truth leaves out.
  - Unanswerable rows: refusal accuracy, i.e. the pipeline answered exactly
    "Not found in the filings." (no LLM judge needed). Answerable rows: answer
    rate, the share not refused, so refusing everything cannot pass the gate.
  - key_facts (no judge): share of answerable rows whose answer states every one of
    the row's `key_facts`. A fact is a figure ("142%", "$57.0 billion", "228,000";
    "~37,000" allows 2%) matched against the answer's figures of the same kind
    (percent, dollars, count) within the fact's rounding, or a phrase matched as
    text. "a | b" accepts either. Wrong figures fail it even when they are in the
    passages, which faithfulness and the citation check cannot see.
Per-question results go to <out>.detail.jsonl for debugging.

Requires AWS credentials for Bedrock (e.g. AWS_PROFILE=rag-admin, AWS_REGION=us-east-1)
and a built index (python -m rag_app.naive.pipeline build --ticker MSFT).
"""

import argparse
import json
import math
import os
import re
import sys
import warnings
from pathlib import Path

BACKEND = os.environ.get("RAG_BACKEND", "bedrock")
_JUDGE_DEFAULTS = {
    "bedrock": ("global.anthropic.claude-sonnet-4-6", "amazon.titan-embed-text-v2:0"),
    "ollama": ("qwen2.5:7b", "mxbai-embed-large"),
}
JUDGE_MODEL = os.environ.get("RAG_JUDGE_MODEL", _JUDGE_DEFAULTS[BACKEND][0])
JUDGE_EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL", _JUDGE_DEFAULTS[BACKEND][1])
METRIC_NAMES = {
    "faithfulness": "faithfulness",
    "answer_relevancy": "answer_relevancy",
    "llm_context_precision_with_reference": "context_precision",
    "context_recall": "context_recall",
    "factual_correctness": "answer_correctness",  # column may carry "(mode=recall)"
}
# Concurrent judge calls. Context metrics send all 6 passages per call, so Sonnet's
# tokens-per-minute quota throttles well before its request quota; 2 is safe.
JUDGE_WORKERS = int(os.environ.get("RAG_JUDGE_WORKERS", "2"))
# A run with more failed judge scores than this is not a usable result: rerun it.
MAX_JUDGE_FAILURES = float(os.environ.get("RAG_MAX_JUDGE_FAILURES", "0.05"))
PLACEHOLDER_SCORES = {
    "faithfulness": 0.0,
    "answer_relevancy": 0.0,
    "context_precision": 0.0,
}


def load_rows(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row["question"] == "..." or row["ground_truth"] == "...":
                continue
            rows.append(row)
    return rows


def is_unanswerable(row):
    return row.get("type") == "unanswerable"


def run_pipeline(questions, pipeline="naive"):
    """Return [{"answer", "contexts", "sources"}] for each question, in order."""
    if pipeline == "rag":
        return run_rag_pipeline(questions)
    from rag_app.naive.pipeline import NaivePipeline

    pipe = NaivePipeline()
    results = []
    for i, q in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {q}", file=sys.stderr)
        results.append(pipe.run(q))
    return results


def run_rag_pipeline(questions):
    """Week 3 pipeline: filters, hybrid retrieval, reranking, abstain gate, cited answer."""
    import asyncio

    from rag_app.generation.chain import build_pipeline
    from rag_app.retrieval.hybrid import open_pool

    async def run():
        pool = await open_pool()
        try:
            pipe = await build_pipeline(pool)
            out = []
            for i, q in enumerate(questions, 1):
                print(f"[{i}/{len(questions)}] {q}", file=sys.stderr)
                ans = await pipe.answer(q)
                v = ans.validation
                out.append(
                    {
                        "answer": ans.text,
                        "contexts": ans.contexts,
                        "sources": [
                            f"[{s.n}] {s.ticker} FY{s.fiscal_year} Item {s.item}"
                            for s in ans.passages
                            if s.n in ans.cited
                        ],
                        "refusal_reason": ans.reason,
                        "citations": None
                        if v is None
                        else {
                            "valid": not (v.invalid or v.uncited),
                            "invalid": v.invalid,
                            "uncited": v.uncited,
                            "unverified_numbers": v.unverified_numbers,
                        },
                        "timings_ms": ans.timings_ms,
                    }
                )
            return out
        finally:
            await pool.close()

    return asyncio.run(run())


_NUM = re.compile(
    r"(?P<cur>\$)?\s?(?P<n>\d[\d,]*(?:\.\d+)?)\s*(?P<pct>%|percent\b)?"
    r"\s*(?P<scale>billion|million|thousand)?",
    re.IGNORECASE,
)
_FACT_NUM = re.compile(
    r"~?\s*\$?\s?\d[\d,]*(?:\.\d+)?\s*(%|billion|million|thousand)?", re.IGNORECASE
)
_SCALE = {"billion": 1e9, "million": 1e6, "thousand": 1e3, "": 1.0}


def figures(text):
    """(kind, value, last-digit unit) for every number in the text; kind = pct | money | count."""
    out = []
    for m in _NUM.finditer(text):
        digits = m.group("n").replace(",", "")
        scale = _SCALE[(m.group("scale") or "").lower()]
        decimals = len(digits.split(".")[1]) if "." in digits else 0
        kind = "pct" if m.group("pct") else "money" if m.group("cur") else "count"
        out.append((kind, float(digits) * scale, 10.0**-decimals * scale))
    return out


def fact_present(fact, answer):
    """A figure within its own rounding (2% with a leading ~), or a phrase as text."""
    if " | " in fact:
        return any(fact_present(f, answer) for f in fact.split(" | "))
    fact = fact.strip()
    if _FACT_NUM.fullmatch(fact):
        approx = fact.startswith("~")
        kind, value, unit = figures(fact.lstrip("~ "))[0]
        tol = 0.02 * value if approx else unit / 2 + 1e-9 * value
        return any(k == kind and abs(v - value) <= tol for k, v, _ in figures(answer))

    def norm(s):
        return re.sub(r"\s+", " ", s).lower()

    return norm(fact) in norm(answer)


def key_fact_scores(rows, results):
    """Share of answerable rows that state all their key facts, plus what each row missed."""
    missing, checked = {}, 0
    for i, (row, res) in enumerate(zip(rows, results, strict=True)):
        facts = row.get("key_facts")
        if is_unanswerable(row) or not facts:
            continue
        checked += 1
        missing[i] = [f for f in facts if not fact_present(f, res["answer"])]
    if not checked:
        return {}, missing
    return {"key_facts": sum(not m for m in missing.values()) / checked}, missing


def citation_scores(results):
    """Share of answered questions whose citations all point at real passages and
    cover every sentence with a figure. Only the rag pipeline reports citations."""
    checked = [r["citations"] for r in results if r.get("citations")]
    if not checked:
        return {}
    return {"citations_valid": sum(c["valid"] for c in checked) / len(checked)}


def refusal_scores(rows, results):
    from rag_app.generation.prompts import NOT_FOUND

    refused = [r["answer"].strip() == NOT_FOUND for r in results]
    unans = [ok for row, ok in zip(rows, refused, strict=True) if is_unanswerable(row)]
    ans = [
        ok for row, ok in zip(rows, refused, strict=True) if not is_unanswerable(row)
    ]
    scores = {}
    if unans:
        scores["refusal_accuracy"] = sum(unans) / len(unans)
    if ans:
        # Share of answerable questions the pipeline answered: the other half of
        # refusal behaviour, as a higher-is-better rate so the gate can hold it.
        scores["answer_rate"] = 1 - sum(ans) / len(ans)
        print(
            f"false refusals on answerable questions: {sum(ans)}/{len(ans)}",
            file=sys.stderr,
        )
    return scores, refused


def _normalized_reason(gen):
    info = getattr(gen, "generation_info", None) or {}
    if "normalized_finish_reason" in info:
        return info["normalized_finish_reason"]
    msg = getattr(gen, "message", None)
    if msg is not None:
        return msg.response_metadata.get("normalized_finish_reason")
    return None


def bedrock_is_finished(response):
    """Ragas's default check only knows OpenAI/Vertex finish reasons, so it rejects
    Bedrock's "end_turn" (normalized to "stop") and flags every complete answer as
    unfinished. Only a max_tokens cutoff (normalized to "length") counts as unfinished.
    """
    reasons = [_normalized_reason(g) for gens in response.generations for g in gens]
    return all(r in (None, "stop") for r in reasons)


def ragas_scores(rows, results):
    """Mean Ragas metrics over answerable rows, plus per-row scores."""
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    from langchain_aws import BedrockEmbeddings, ChatBedrockConverse
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        FactualCorrectness,
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )

    samples = [
        {
            "user_input": row["question"],
            "response": res["answer"],
            "retrieved_contexts": res["contexts"],
            "reference": row["ground_truth"],
        }
        for row, res in zip(rows, results, strict=True)
    ]
    # Ragas raises LLMDidNotFinishException if the judge's output is cut off, so
    # leave room for the long JSON that Faithfulness and context metrics return.
    if BACKEND == "ollama":
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings

        from rag_app.naive.pipeline import OLLAMA_URL

        judge = LangchainLLMWrapper(
            ChatOpenAI(
                model=JUDGE_MODEL,
                base_url=OLLAMA_URL,
                api_key="ollama",
                temperature=0,
                max_tokens=4096,
            )
        )
        # Send plain strings, not tokens: Ollama can't read OpenAI's tiktoken input.
        embeddings = LangchainEmbeddingsWrapper(
            OpenAIEmbeddings(
                model=JUDGE_EMBED_MODEL,
                base_url=OLLAMA_URL,
                api_key="ollama",
                check_embedding_ctx_length=False,
            )
        )
    else:
        from botocore.config import Config

        # Adaptive mode backs off and rate-limits the client after a throttle, below
        # Ragas's own retries; together they ride out a busy quota instead of failing.
        retry_config = Config(retries={"max_attempts": 10, "mode": "adaptive"})
        judge = LangchainLLMWrapper(
            ChatBedrockConverse(
                model=JUDGE_MODEL, temperature=0, max_tokens=4096, config=retry_config
            ),
            is_finished_parser=bedrock_is_finished,
        )
        embeddings = LangchainEmbeddingsWrapper(
            BedrockEmbeddings(model_id=JUDGE_EMBED_MODEL, config=retry_config)
        )
    result = evaluate(
        EvaluationDataset.from_list(samples),
        metrics=[
            Faithfulness(),
            ResponseRelevancy(),
            LLMContextPrecisionWithReference(),
            LLMContextRecall(),
            FactualCorrectness(mode="recall"),
        ],
        llm=judge,
        embeddings=embeddings,
        run_config=RunConfig(max_workers=JUDGE_WORKERS, max_retries=10, max_wait=120),
    )
    df = result.to_pandas()
    columns = {
        c: METRIC_NAMES[base]
        for c in df.columns
        for base in METRIC_NAMES
        if c == base or c.startswith(base + "(")
    }
    per_row = [
        {name: _num(df.iloc[i][c]) for c, name in columns.items()}
        for i in range(len(df))
    ]
    means = {name: float(df[c].mean(skipna=True)) for c, name in columns.items()}
    failed = int(df[list(columns)].isna().sum().sum())
    total = len(df) * len(columns)
    if failed:  # a judge call that errored or was cut off scores NaN and is left out of the mean
        print(
            f"::warning::{failed}/{total} Ragas scores failed (NaN), excluded from means",
            file=sys.stderr,
        )
    if total and failed / total > MAX_JUDGE_FAILURES:
        raise SystemExit(
            f"{failed}/{total} Ragas scores failed (over {MAX_JUDGE_FAILURES:.0%}), most "
            "likely Bedrock throttling: the means are not usable. Rerun with fewer "
            "workers (RAG_JUDGE_WORKERS=1)."
        )
    return means, per_row


def by_type(rows, per_row):
    """Mean of each Ragas metric per question type, e.g. to see cross-year correctness."""
    groups = {}
    for i, scores in per_row.items():
        t = rows[i].get("type", "single_fact")
        for name, v in scores.items():
            if v is not None:
                groups.setdefault(t, {}).setdefault(name, []).append(v)
    return {
        t: {"n": sum(1 for i in per_row if rows[i].get("type", "single_fact") == t)}
        | {name: round(sum(vs) / len(vs), 4) for name, vs in sorted(m.items())}
        for t, m in sorted(groups.items())
    }


def record(args, scores, breakdown):
    import subprocess

    import psycopg
    from psycopg.types.json import Jsonb

    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    config = {
        "kind": "ragas",
        "pipeline": args.pipeline,
        "judge": JUDGE_MODEL,
        "judge_embeddings": JUDGE_EMBED_MODEL,
        "ragas": not args.no_ragas,
    }
    profile = os.environ.get("RAG_LLM") or args.pipeline
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        conn.execute(
            "INSERT INTO eval_runs (git_sha, profile, dataset, config, metrics) VALUES (%s, %s, %s, %s, %s)",
            (
                sha or None,
                profile,
                args.dataset,
                Jsonb(config),
                Jsonb({**scores, "by_type": breakdown}),
            ),
        )


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else round(f, 4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--pipeline",
        choices=["naive", "rag"],
        default="naive",
        help="naive = Week 1 baseline; rag = hybrid + rerank + cited generation",
    )
    parser.add_argument(
        "--no-ragas",
        action="store_true",
        help="Skip the LLM judge: refusal and citation scores only",
    )
    parser.add_argument(
        "--record", action="store_true", help="Store the run in eval_runs"
    )
    args = parser.parse_args()

    rows = load_rows(args.dataset)
    breakdown = {}
    if not rows:
        print(
            "::warning::No non-placeholder rows in dataset; placeholder scores written"
        )
        scores, detail = PLACEHOLDER_SCORES, []
    else:
        results = run_pipeline([r["question"] for r in rows], args.pipeline)
        scores, refused = refusal_scores(rows, results)
        scores.update(citation_scores(results))
        facts, missing = key_fact_scores(rows, results)
        scores.update(facts)

        answerable = [i for i, r in enumerate(rows) if not is_unanswerable(r)]
        per_row = {}
        if answerable and not args.no_ragas:
            means, row_scores = ragas_scores(
                [rows[i] for i in answerable], [results[i] for i in answerable]
            )
            scores = {**means, **scores}
            per_row = dict(zip(answerable, row_scores, strict=True))
            breakdown = by_type(rows, per_row)

        detail = [
            {
                "id": row.get("id"),
                "type": row.get("type"),
                "question": row["question"],
                "ground_truth": row["ground_truth"],
                "answer": res["answer"],
                "sources": res.get("sources"),
                "refused": refused[i],
                "refusal_reason": res.get("refusal_reason"),
                "citations": res.get("citations"),
                "missing_facts": missing.get(i),
                "timings_ms": res.get("timings_ms"),
                "scores": per_row.get(i, {}),
            }
            for i, (row, res) in enumerate(zip(rows, results, strict=True))
        ]

    scores = {k: round(v, 4) for k, v in scores.items()}
    Path(args.out).write_text(json.dumps(scores, indent=2) + "\n")
    detail_path = Path(args.out).with_suffix(".detail.jsonl")
    with open(detail_path, "w") as f:
        f.writelines(json.dumps(d, ensure_ascii=False) + "\n" for d in detail)
    print(json.dumps(scores, indent=2))
    if breakdown:
        print(json.dumps({"by_type": breakdown}, indent=2), file=sys.stderr)
    print(f"per-question detail: {detail_path}", file=sys.stderr)
    if args.record:
        record(args, scores, breakdown)
        print("Recorded in eval_runs", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
