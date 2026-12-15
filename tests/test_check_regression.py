"""Tests for eval/check_regression.py."""

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "check_regression", ROOT / "eval" / "check_regression.py"
)
C = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = C
spec.loader.exec_module(C)

BASE = {"faithfulness": 0.99, "context_recall": 0.975, "key_facts": 0.975}


def statuses(results, tolerance=0.03):
    checks, _ = C.compare(BASE, results, tolerance)
    return {c.metric: c.status for c in checks}


def test_within_tolerance_passes_and_beyond_fails():
    s = statuses({"faithfulness": 0.97, "context_recall": 0.94, "key_facts": 1.0})
    assert s == {"faithfulness": "ok", "context_recall": "regressed", "key_facts": "ok"}
    assert (
        statuses({"faithfulness": 0.99, "context_recall": 0.975, "key_facts": 1.01})[
            "key_facts"
        ]
        == "improved"
    )


def test_missing_null_and_nan_metrics_fail():
    s = statuses({"faithfulness": float("nan"), "context_recall": None})
    assert s == {
        "faithfulness": "missing",
        "context_recall": "missing",
        "key_facts": "missing",
    }


def test_one_question_of_40_is_within_the_default_tolerance_two_are_not():
    assert statuses({**BASE, "key_facts": 0.95})["key_facts"] == "ok"
    assert statuses({**BASE, "key_facts": 0.925})["key_facts"] == "regressed"


def test_extra_result_metrics_are_listed_not_gated():
    checks, ungated = C.compare(BASE, {**BASE, "answer_correctness": 0.5, "note": "x"})
    assert ungated == ["answer_correctness"]
    assert not any(c.failed for c in checks)


def test_main_exit_code_markdown_and_step_summary(tmp_path, monkeypatch):
    base, res, md, summary = (
        tmp_path / n for n in ("b.json", "r.json", "t.md", "s.md")
    )
    base.write_text(json.dumps(BASE))
    res.write_text(json.dumps({**BASE, "key_facts": 0.9}))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    argv = ["--baseline", str(base), "--results", str(res), "--markdown", str(md)]
    assert C.main(argv) == 1
    assert "Eval gate failed:** key_facts" in md.read_text()
    assert md.read_text() == summary.read_text()
    res.write_text(json.dumps(BASE))
    assert C.main(argv) == 0


def test_committed_baseline_gates_every_reported_metric():
    base = json.loads((ROOT / "eval" / "baseline.json").read_text())
    gated = {"context_recall", "key_facts", "refusal_accuracy", "answer_rate"}
    assert gated <= set(base)
