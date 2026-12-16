"""Compare an eval run with the committed baseline; exit 1 on any regression.

    python eval/check_regression.py --baseline eval/baseline.json --results eval/results.json
    python eval/check_regression.py ... --markdown eval/regression.md   # table for a PR comment

Every metric in the baseline is gated. A metric fails when it is missing from the
results, is not a number (a crashed judge writes NaN or null), or is more than
--tolerance below its baseline. Every gated metric is higher-is-better. Metrics in
the results but not in the baseline are listed and not gated: adding one to the
gate means committing it to the baseline. When GITHUB_STEP_SUMMARY is set (GitHub
Actions), the table is also written to the job summary.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TOLERANCE = 0.03  # about one question in 40; see docs/decisions.md


@dataclass(frozen=True)
class Check:
    metric: str
    baseline: float
    value: float | None  # None when missing or not a number
    status: str  # ok | improved | regressed | missing

    @property
    def failed(self) -> bool:
        return self.status in ("regressed", "missing")


def _number(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, int | float):
        return None
    return None if math.isnan(v) else float(v)


def compare(
    baseline: dict[str, Any], results: dict[str, Any], tolerance: float = TOLERANCE
) -> tuple[list[Check], list[str]]:
    """One Check per baseline metric, plus result metrics the baseline does not gate."""
    checks = []
    for metric, base in baseline.items():
        b = _number(base)
        if b is None:
            raise SystemExit(f"Baseline {metric!r} is not a number: {base!r}")
        v = _number(results.get(metric))
        if v is None:
            status = "missing"
        elif v < b - tolerance:
            status = "regressed"
        elif v > b + tolerance:
            status = "improved"
        else:
            status = "ok"
        checks.append(Check(metric, b, v, status))
    ungated = sorted(
        k for k, v in results.items() if k not in baseline and _number(v) is not None
    )
    return checks, ungated


ICON = {"ok": "✅", "improved": "⬆️", "regressed": "❌", "missing": "❌"}


def render(
    checks: Sequence[Check],
    ungated: Sequence[str],
    results: dict[str, Any],
    tolerance: float,
) -> str:
    failed = [c.metric for c in checks if c.failed]
    head = (
        f"**Eval gate failed:** {', '.join(failed)}"
        if failed
        else "**Eval gate passed**"
    )
    lines = [
        head,
        "",
        "| Metric | Baseline | This run | Change | |",
        "| --- | --- | --- | --- | --- |",
    ]
    for c in checks:
        now = "missing" if c.value is None else f"{c.value:.3f}"
        delta = "—" if c.value is None else f"{c.value - c.baseline:+.3f}"
        lines.append(
            f"| {c.metric} | {c.baseline:.3f} | {now} | {delta} | {ICON[c.status]} |"
        )
    lines += [
        "",
        f"A metric fails if it is missing or more than {tolerance:.2f} below its baseline.",
    ]
    if ungated:
        listed = ", ".join(f"{m} {results[m]:.3f}" for m in ungated)
        lines.append(f"Not gated: {listed}.")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--tolerance", type=float, default=TOLERANCE)
    p.add_argument("--markdown", help="Also write the table to this file")
    a = p.parse_args(argv)

    baseline = json.loads(Path(a.baseline).read_text())
    results = json.loads(Path(a.results).read_text())
    checks, ungated = compare(baseline, results, a.tolerance)
    table = render(checks, ungated, results, a.tolerance)
    print(table)
    if a.markdown:
        Path(a.markdown).write_text(table)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write(table)
    return 1 if any(c.failed for c in checks) else 0


if __name__ == "__main__":
    sys.exit(main())
