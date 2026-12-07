"""Score the RAG pipeline on the golden set and write aggregate metrics.

Usage:
    python eval/run_ragas.py --dataset eval/dataset.jsonl --out eval/results.json
    python eval/run_ragas.py ... --pipeline rag              # Week 3 pipeline (generation/chain.py)
    python eval/run_ragas.py ... --pipeline rag --no-ragas   # refusals and citations only, no judge

Each dataset line has at least {"question", "ground_truth"}; golden rows also
carry "type" (single_fact | cross_year | unanswerable) and evidence quotes.
Placeholder rows (question or ground_truth equal to "...") are skipped.

Scoring:
  - Answerable rows: Ragas faithfulness, answer relevancy, context precision and
    context recall, judged by a Claude model on Bedrock (RAG_JUDGE_MODEL).
  - Unanswerable rows: refusal accuracy, i.e. the pipeline answered exactly
    "Not found in the filings." (no LLM judge needed).
Per-question results go to <out>.detail.jsonl for debugging.

Requires AWS credentials for Bedrock (e.g. AWS_PROFILE=rag-admin, AWS_REGION=us-east-1)
and a built index (python -m rag_app.naive.pipeline build --ticker MSFT).
"""

import argparse
import json
import math
import os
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
}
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
        # Reported, not gated: lower is better, and check_regression assumes higher is better.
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
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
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
        judge = LangchainLLMWrapper(
            ChatBedrockConverse(model=JUDGE_MODEL, temperature=0, max_tokens=4096),
            is_finished_parser=bedrock_is_finished,
        )
        embeddings = LangchainEmbeddingsWrapper(
            BedrockEmbeddings(model_id=JUDGE_EMBED_MODEL)
        )
    result = evaluate(
        EvaluationDataset.from_list(samples),
        metrics=[
            Faithfulness(),
            ResponseRelevancy(),
            LLMContextPrecisionWithReference(),
            LLMContextRecall(),
        ],
        llm=judge,
        embeddings=embeddings,
    )
    df = result.to_pandas()
    per_row = [
        {METRIC_NAMES[c]: _num(df.iloc[i][c]) for c in METRIC_NAMES if c in df.columns}
        for i in range(len(df))
    ]
    means = {
        METRIC_NAMES[c]: float(df[c].mean(skipna=True))
        for c in METRIC_NAMES
        if c in df.columns
    }
    return means, per_row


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
    args = parser.parse_args()

    rows = load_rows(args.dataset)
    if not rows:
        print(
            "::warning::No non-placeholder rows in dataset; placeholder scores written"
        )
        scores, detail = PLACEHOLDER_SCORES, []
    else:
        results = run_pipeline([r["question"] for r in rows], args.pipeline)
        scores, refused = refusal_scores(rows, results)
        scores.update(citation_scores(results))

        answerable = [i for i, r in enumerate(rows) if not is_unanswerable(r)]
        per_row = {}
        if answerable and not args.no_ragas:
            means, row_scores = ragas_scores(
                [rows[i] for i in answerable], [results[i] for i in answerable]
            )
            scores = {**means, **scores}
            per_row = dict(zip(answerable, row_scores, strict=True))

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
    print(f"per-question detail: {detail_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
