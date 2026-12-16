"""The demo page's data files, and the API serving the page for local work."""

import json
import runpy
from pathlib import Path

from fastapi.testclient import TestClient

from rag_app.api.main import create_app

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"


def test_filings_json_matches_the_corpus():
    build = runpy.run_path(str(ROOT / "scripts" / "build_site_filings.py"))["build"]
    assert (SITE / "filings.json").read_text() == build(), (
        "run: python scripts/build_site_filings.py"
    )


def test_recorded_examples_are_all_or_nothing():
    examples = json.loads((SITE / "examples.json").read_text())
    assert all(3 <= len(e["question"]) <= 1000 for e in examples)
    recorded = [e for e in examples if "answer" in e]
    assert len(recorded) in (0, len(examples))
    for e in recorded:
        numbers = {p["n"] for p in e["answer"]["passages"]}
        assert e["recorded_on"] and set(e["answer"]["cited"]) <= numbers


class Ready:
    profile = "test"

    async def ping(self):
        pass


def test_page_is_served_next_to_the_api(monkeypatch):
    monkeypatch.setenv("RAG_SITE_DIR", str(SITE))
    with TestClient(create_app(Ready(), Ready(), api_keys=set())) as client:
        assert "<title>10-K Analyst</title>" in client.get("/").text
        assert client.get("/app.js").status_code == 200
        assert client.get("/readyz").json()["status"] == "ready"

    monkeypatch.delenv("RAG_SITE_DIR")
    with TestClient(create_app(Ready(), Ready(), api_keys=set())) as client:
        assert client.get("/").status_code == 404
