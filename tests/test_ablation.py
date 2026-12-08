"""Offline tests for eval/ablation.py: config selection and the README table."""

import datetime as dt
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("ablation", ROOT / "eval" / "ablation.py")
A = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = A
spec.loader.exec_module(A)


def test_default_selection_is_core_rows_in_order():
    keys = [c.key for c in A.selected(None, [])]
    assert keys == ["1", "1b", "1b-oracle", "2", "3", "4", "5"]
    assert [c.key for c in A.selected(None, ["5-d10"])][-1] == "5-d10"
    assert [c.key for c in A.selected(["5", "4"], [])] == ["5", "4"]


def test_unknown_key_is_rejected():
    with pytest.raises(SystemExit):
        A.selected(["9"], [])


def test_every_config_parses_with_the_metrics_cli():
    M = A._metrics_module()
    for c in A.CONFIGS:
        M.build_parser().parse_args([*c.flags, "--dataset", "x", "--out", "y"])


def _run(key, hit, lat=None):
    m = {"hit@6": hit, "mrr@20": 0.5, "evidence_recall@6": 0.75}
    if lat:
        m["latency_ms"] = {"p50": lat[0], "p95": lat[1]}
    return {
        "config": {"ablation": key, "label": A.BY_KEY[key].label},
        "metrics": m,
        "git_sha": "abc1234",
        "dataset": "eval/dataset.jsonl",
        "created_at": dt.datetime(2026, 12, 14),
    }


def test_render_orders_rows_bolds_current_and_shows_latency():
    table = A.render(
        [_run("5", 1.0, (564, 6063)), _run("1", 0.58), _run("1b-oracle", 0.9)]
    )
    rows = [line for line in table.splitlines() if line.startswith("| ")][2:]
    assert rows[0].startswith("| 1 |")
    assert rows[1].startswith("| — |")  # oracle rows are a ceiling, not a numbered step
    assert "**1.00**" in rows[2] and "564 / 6,063" in rows[2]
    assert rows[0].endswith("| — |")  # naive has no latency
    assert "commit `abc1234`" in table


def test_write_readme_replaces_only_between_markers(tmp_path, monkeypatch):
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{A.START}\nold\n{A.END}\nafter\n")
    monkeypatch.setattr(A, "README", readme)
    A.write_readme("new table")
    assert readme.read_text() == f"intro\n{A.START}\nnew table\n{A.END}\nafter\n"
