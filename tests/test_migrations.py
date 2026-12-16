"""Migration round-trip against a real Postgres + pgvector.

Skipped unless TEST_DATABASE_URL is set. It drops and recreates every table, so
point it at a throwaway database, never one with data you want:

    TEST_DATABASE_URL=postgresql://rag:rag@localhost:5432/rag_test pytest tests/test_migrations.py
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")

TABLES = {
    "documents",
    "chunks",
    "chunk_embeddings",
    "query_log",
    "answer_cache",
    "eval_runs",
    "daily_usage",
}


def alembic(*args: str) -> str:
    result = subprocess.run(
        [sys.executable, "-m", "alembic", *args],
        cwd=ROOT,
        env={**os.environ, "DATABASE_URL": URL},
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout + result.stderr


def tables() -> set[str]:
    import psycopg

    with psycopg.connect(URL) as conn:
        rows = conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
        ).fetchall()
    return {r[0] for r in rows} - {"alembic_version"}


def test_upgrade_downgrade_upgrade():
    alembic("downgrade", "base")
    assert tables() == set()

    alembic("upgrade", "head")
    assert tables() == TABLES
    assert "0002 (head)" in alembic("current")

    alembic("downgrade", "base")
    assert tables() == set()

    alembic("upgrade", "head")  # leave the schema in place for other integration tests
    assert tables() == TABLES
