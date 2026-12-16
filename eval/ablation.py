"""Ablation runner: every retrieval config on the same golden set, recorded and tabulated.

Each config is a set of eval/retrieval_metrics.py flags. A run stores one eval_runs row
per config, tagged with the config's key and a shared run_group, then rewrites the
README table between the ablation markers from those rows. The README is generated
from the database, never typed by hand.

    # The core rows (1-5), recorded, README rewritten:
    uv run python eval/ablation.py run

    # Add optional rows (local reranker needs `uv sync --extra local`):
    uv run python eval/ablation.py run --with 5-nobatch 5-d10 5-nohdr 5-h2 5-ctx

    # Only some rows (e.g. after a change that touches reranking):
    uv run python eval/ablation.py run --only 4 5 5-d10

    # Rebuild the README table from the latest recorded run group, no retrieval:
    uv run python eval/ablation.py table
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
OUT_DIR = ROOT / "eval" / "ablation"
START, END = "<!-- ablation:start -->", "<!-- ablation:end -->"
COHERE = "bedrock:cohere.rerank-v3-5:0"
BGE = "local:BAAI/bge-reranker-v2-m3"


@dataclass(frozen=True)
class Config:
    key: str  # README row label, also stored in eval_runs.config.ablation
    label: str
    flags: tuple[str, ...]
    current: bool = False  # the deployed pipeline: bold in the table
    optional: bool = False  # only with --with


CONFIGS: tuple[Config, ...] = (
    Config(
        "1",
        "Naive: fixed 512-token windows over the whole filing, NumPy search",
        ("--retriever", "naive"),
    ),
    Config(
        "1b",
        "Section-aware chunks with header lines (Items 1, 1A, 7), pgvector",
        ("--retriever", "pgvector"),
    ),
    Config(
        "1b-oracle",
        "1b with each question's true ticker and year as filters (ceiling for filter extraction)",
        ("--retriever", "pgvector", "--filters", "oracle", "--no-per-entity"),
    ),
    Config(
        "2",
        "Keyword only: Postgres full text, `ts_rank`",
        ("--retriever", "keyword"),
    ),
    Config(
        "3",
        "Hybrid: dense + keyword fused with RRF (k = 60)",
        ("--retriever", "hybrid"),
    ),
    Config(
        "4",
        "3 + ticker/year filters extracted from the question, one search per company or year",
        ("--retriever", "hybrid", "--filters", "extracted"),
    ),
    Config(
        "5",
        "4 + Cohere Rerank 3.5 on Bedrock (current pipeline)",
        ("--retriever", "hybrid", "--filters", "extracted", "--rerank", COHERE),
        current=True,
    ),
    Config(
        "5-d10",
        "5 with 10 rerank candidates per search instead of 20",
        (
            "--retriever",
            "hybrid",
            "--filters",
            "extracted",
            "--rerank",
            COHERE,
            "--depth",
            "10",
        ),
        optional=True,
    ),
    Config(
        "5-nobatch",
        "5 with one rerank call per company or year instead of one per question",
        (
            "--retriever",
            "hybrid",
            "--filters",
            "extracted",
            "--rerank",
            COHERE,
            "--no-batch-rerank",
        ),
        optional=True,
    ),
    Config(
        "4-bge",
        "4 + bge-reranker-v2-m3, local",
        ("--retriever", "hybrid", "--filters", "extracted", "--rerank", BGE),
        optional=True,
    ),
    Config(
        "5-nohdr",
        "5 on chunks without header lines",
        (
            "--retriever",
            "hybrid",
            "--filters",
            "extracted",
            "--rerank",
            COHERE,
            "--chunker",
            "section-800-nohdr",
        ),
        optional=True,
    ),
    Config(
        "5-h2",
        "5 on header v2 chunks (company name and fiscal year end in each header)",
        (
            "--retriever",
            "hybrid",
            "--filters",
            "extracted",
            "--rerank",
            COHERE,
            "--chunker",
            "section-800-h2",
        ),
        optional=True,
    ),
    Config(
        "5-ctx",
        "5 on chunks with LLM-written context (contextual retrieval)",
        (
            "--retriever",
            "hybrid",
            "--filters",
            "extracted",
            "--rerank",
            COHERE,
            "--chunker",
            "section-800-ctx",
        ),
        optional=True,
    ),
)
BY_KEY = {c.key: c for c in CONFIGS}


def _metrics_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "retrieval_metrics", ROOT / "eval" / "retrieval_metrics.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses look their module up here
    spec.loader.exec_module(mod)
    return mod


def selected(only: Sequence[str] | None, extra: Sequence[str]) -> list[Config]:
    for key in [*(only or []), *extra]:
        if key not in BY_KEY:
            raise SystemExit(f"Unknown config {key!r}; known: {', '.join(BY_KEY)}")
    if only:
        return [BY_KEY[k] for k in only]
    return [c for c in CONFIGS if not c.optional or c.key in extra]


def run(configs: Sequence[Config], dataset: str, record: bool, pause: float = 0) -> str:
    M = _metrics_module()
    group = str(uuid.uuid4())
    OUT_DIR.mkdir(exist_ok=True)
    failed = []
    reranked_before = False
    for c in configs:
        reranks = "--rerank" in c.flags
        if pause and reranks and reranked_before:  # let the per-minute quota recover
            print(f"[{c.key}] pausing {pause:.0f} s", file=sys.stderr)
            time.sleep(pause)
        reranked_before = reranked_before or reranks
        print(f"[{c.key}] {c.label}", file=sys.stderr)
        argv = [*c.flags, "--dataset", dataset, "--out", str(OUT_DIR / f"{c.key}.json")]
        if record:
            argv.append("--record")
        args = M.build_parser().parse_args(argv)
        args.extra_config = {"ablation": c.key, "label": c.label, "run_group": group}
        try:
            M.evaluate(args, quiet=True)
        except Exception as e:  # noqa: BLE001 - one broken row (e.g. chunker not ingested) shouldn't stop the rest
            failed.append(c.key)
            print(f"[{c.key}] failed: {type(e).__name__}: {e}", file=sys.stderr)
    if failed:
        print(f"Failed: {', '.join(failed)}", file=sys.stderr)
    return group


# --- Table ----------------------------------------------------------------------


def load_group(group: str | None) -> list[dict[str, Any]]:
    import psycopg

    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        if group is None:
            row = conn.execute(
                "SELECT config->>'run_group' FROM eval_runs "
                "WHERE config ? 'run_group' ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
            if not row:
                raise SystemExit(
                    "No ablation runs in eval_runs yet; run `ablation.py run` first"
                )
            group = row[0]
        rows = conn.execute(
            "SELECT config, metrics, git_sha, dataset, created_at FROM eval_runs "
            "WHERE config->>'run_group' = %s ORDER BY created_at",
            (group,),
        ).fetchall()
    return [
        {"config": c, "metrics": m, "git_sha": sha, "dataset": ds, "created_at": at}
        for c, m, sha, ds, at in rows
    ]


def _dataset_counts(path: str) -> tuple[int, int]:
    rows = [json.loads(x) for x in (ROOT / path).read_text().splitlines() if x.strip()]
    answerable = sum(
        1 for r in rows if r.get("type") != "unanswerable" and r.get("evidence")
    )
    return answerable, len(rows)


def _fmt(v: Any, bold: bool) -> str:
    s = "—" if v is None else f"{v:.2f}"
    return f"**{s}**" if bold and v is not None else s


def _latency(m: dict[str, Any]) -> str:
    lat = m.get("latency_ms")
    return f"{lat['p50']:,} / {lat['p95']:,}" if lat else "—"


def _retries(m: dict[str, Any]) -> str:
    """Throttled rerank attempts: a row with many of them has inflated latency."""
    r = (m.get("rerank_call_ms") or {}).get("retries")
    return "—" if r is None else str(r)


def render(runs: Sequence[dict[str, Any]]) -> str:
    order = {c.key: i for i, c in enumerate(CONFIGS)}
    runs = sorted(runs, key=lambda r: order.get(r["config"].get("ablation"), 99))
    answerable, total = _dataset_counts(runs[0]["dataset"])
    when = runs[0]["created_at"].strftime("%Y-%m-%d")
    sha = runs[0]["git_sha"] or "unknown"
    caption = (
        f"Retrieval only (no answer generation, no LLM judge), on the {answerable} answerable "
        f"questions of a {total}-question golden set across all 10 companies. Titan Text "
        f"Embeddings V2 throughout. Generated by `eval/ablation.py` from the `eval_runs` "
        f"table ({when}, commit `{sha}`)."
    )
    lines = [
        caption,
        "",
        (
            "| # | Setup | hit@6 | MRR@20 | Evidence recall@6 "
            "| Latency p50 / p95 (ms) | Rerank retries |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in runs:
        key = r["config"].get("ablation", "?")
        cfg = BY_KEY.get(key)
        current = bool(cfg and cfg.current)
        label = r["config"].get("label") or (cfg.label if cfg else key)
        if current:
            label = f"**{label}**"
        m = r["metrics"]
        num = (
            "—" if "-" in key else key
        )  # variants (oracle ceiling, other rerankers, ...) are not numbered steps
        lines.append(
            f"| {num} | {label} | {_fmt(m.get('hit@6'), current)} | "
            f"{_fmt(m.get('mrr@20'), current)} | {_fmt(m.get('evidence_recall@6'), current)} | "
            f"{_latency(m)} | {_retries(m)} |"
        )
    note = (
        "Rerank retries are Bedrock throttling: a row with many was slowed by quota "
        "use, so its latency is not comparable with the others."
    )
    lines += ["", note]
    return "\n".join(lines)


def write_readme(table: str) -> None:
    text = README.read_text()
    if START not in text or END not in text:
        raise SystemExit(f"README needs {START} and {END} around the results table")
    pattern = re.compile(re.escape(START) + r".*?" + re.escape(END), re.DOTALL)
    README.write_text(pattern.sub(lambda _: f"{START}\n{table}\n{END}", text, count=1))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="eval/ablation.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="Run configs, record them, rewrite the README table")
    r.add_argument("--dataset", default="eval/dataset.jsonl")
    r.add_argument("--only", nargs="+", metavar="KEY", help="Run just these configs")
    r.add_argument(
        "--with",
        dest="extra",
        nargs="+",
        default=[],
        metavar="KEY",
        help="Add optional configs: " + ", ".join(c.key for c in CONFIGS if c.optional),
    )
    r.add_argument(
        "--no-record", action="store_true", help="Write eval/ablation/*.json only"
    )
    r.add_argument(
        "--pause",
        type=float,
        default=60,
        help="Seconds to wait between reranking configs, so throttling from one row "
        "does not slow the next (0 to disable)",
    )
    t = sub.add_parser("table", help="Rewrite the README table from eval_runs")
    t.add_argument("--group", help="run_group id; default the latest")
    t.add_argument(
        "--print", action="store_true", help="Print the table, leave the README alone"
    )
    sub.add_parser("list", help="List the configs")
    args = ap.parse_args(argv)

    if args.cmd == "list":
        for c in CONFIGS:
            print(f"{c.key:10} {'(optional) ' if c.optional else ''}{c.label}")
        return 0
    if args.cmd == "run":
        configs = selected(args.only, args.extra)
        group = run(configs, args.dataset, record=not args.no_record, pause=args.pause)
        if args.no_record:
            return 0
        if args.only:  # a partial run would drop rows from the table
            print(
                f"Recorded as run_group {group}; README left as is (partial run).",
                file=sys.stderr,
            )
            return 0
        table = render(load_group(group))
    else:
        table = render(load_group(args.group))
        if args.print:
            print(table)
            return 0
    write_readme(table)
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
