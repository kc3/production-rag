"""Initial schema: documents, chunks, chunk embeddings, query log, answer cache, eval runs.

Revision ID: 0001
Revises:
Create Date: 2026-12-04

Design notes
- chunks holds text once per chunking strategy (`chunker`, e.g. "fixed-512"), so
  ablations can compare chunkers side by side on the same filings.
- chunk_embeddings holds one vector per (chunk, embedding model). Vectors from
  different models are never compared: every vector query filters on
  embedding_model. Titan V2 and mxbai-embed-large are both 1,024-d.
- ticker and fiscal_year are copied onto chunks so filtered searches need no join.
- tsv is a generated column, so keyword search stays in sync with the text.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql as pg

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

EMBED_DIM = 1024


def _created_at(name: str = "created_at") -> sa.Column:
    return sa.Column(
        name, sa.TIMESTAMP(timezone=True), server_default=sa.func.now(), nullable=False
    )


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "documents",
        sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
        sa.Column("ticker", sa.Text, nullable=False),
        sa.Column("company", sa.Text, nullable=False),
        sa.Column("cik", sa.Integer, nullable=False),
        sa.Column("fiscal_year", sa.SmallInteger, nullable=False),
        sa.Column("period_end", sa.Date, nullable=False),
        sa.Column("filed", sa.Date, nullable=False),
        sa.Column("accession", sa.Text, nullable=False, unique=True),
        sa.Column("sec_url", sa.Text, nullable=False),
        sa.Column("sha256", sa.CHAR(64)),
        sa.Column("raw_uri", sa.Text, comment="Local path in dev, s3:// URI in prod"),
        _created_at("ingested_at"),
        sa.UniqueConstraint("ticker", "fiscal_year"),
    )

    op.create_table(
        "chunks",
        sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
        sa.Column(
            "document_id",
            sa.BigInteger,
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "chunker",
            sa.Text,
            nullable=False,
            comment='Chunking strategy, e.g. "fixed-512"',
        ),
        sa.Column("ticker", sa.Text, nullable=False),
        sa.Column("fiscal_year", sa.SmallInteger, nullable=False),
        sa.Column("item", sa.Text, comment='10-K Item, e.g. "1A"; null if unknown'),
        sa.Column("heading", sa.Text),
        sa.Column("position", sa.Integer, nullable=False),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("token_count", sa.Integer, nullable=False),
        sa.Column("content_hash", sa.CHAR(64), nullable=False),
        sa.Column(
            "tsv",
            pg.TSVECTOR,
            sa.Computed(
                "to_tsvector('english', coalesce(heading, '') || ' ' || text)",
                persisted=True,
            ),
        ),
        sa.UniqueConstraint("document_id", "chunker", "position"),
    )
    op.create_index("ix_chunks_filter", "chunks", ["chunker", "ticker", "fiscal_year"])
    op.create_index("ix_chunks_tsv", "chunks", ["tsv"], postgresql_using="gin")

    op.create_table(
        "chunk_embeddings",
        sa.Column(
            "chunk_id",
            sa.BigInteger,
            sa.ForeignKey("chunks.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("embedding_model", sa.Text, nullable=False),
        sa.Column("embedding", Vector(EMBED_DIM), nullable=False),
        _created_at(),
        sa.PrimaryKeyConstraint("chunk_id", "embedding_model"),
    )
    op.create_index(
        "ix_chunk_embeddings_hnsw",
        "chunk_embeddings",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )

    op.create_table(
        "query_log",
        sa.Column(
            "request_id",
            pg.UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        _created_at(),
        sa.Column("question", sa.Text, nullable=False),
        sa.Column(
            "filters", pg.JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")
        ),
        sa.Column(
            "profile", sa.Text, nullable=False, comment="Model/provider profile name"
        ),
        sa.Column("chunk_ids", pg.ARRAY(sa.BigInteger)),
        sa.Column("scores", pg.JSONB),
        sa.Column(
            "stage_ms", pg.JSONB, comment='Per-stage latency, e.g. {"dense": 41}'
        ),
        sa.Column("tokens_in", sa.Integer),
        sa.Column("tokens_out", sa.Integer),
        sa.Column("cost_usd", sa.Numeric(10, 6)),
        sa.Column("answer", sa.Text),
        sa.Column("refused", sa.Boolean),
        sa.Column("feedback", sa.SmallInteger),
        sa.Column("feedback_note", sa.Text),
        sa.Column("feedback_at", sa.TIMESTAMP(timezone=True)),
        sa.CheckConstraint("feedback IN (-1, 1)", name="ck_query_log_feedback"),
    )
    op.create_index("ix_query_log_created_at", "query_log", ["created_at"])

    op.create_table(
        "answer_cache",
        sa.Column(
            "query_hash",
            sa.CHAR(64),
            nullable=False,
            comment="sha256 of normalised question + filters",
        ),
        sa.Column("profile", sa.Text, nullable=False),
        sa.Column("answer", sa.Text, nullable=False),
        sa.Column("citations", pg.JSONB, nullable=False),
        _created_at(),
        sa.PrimaryKeyConstraint("query_hash", "profile"),
        comment="Exact-repeat cache. Ingest truncates it whenever the corpus changes.",
    )

    op.create_table(
        "eval_runs",
        sa.Column(
            "run_id",
            pg.UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        _created_at(),
        sa.Column("git_sha", sa.Text),
        sa.Column("profile", sa.Text),
        sa.Column("dataset", sa.Text, nullable=False),
        sa.Column(
            "config", pg.JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")
        ),
        sa.Column("metrics", pg.JSONB, nullable=False),
    )
    op.create_index("ix_eval_runs_created_at", "eval_runs", ["created_at"])


def downgrade() -> None:
    for table in (
        "eval_runs",
        "answer_cache",
        "query_log",
        "chunk_embeddings",
        "chunks",
        "documents",
    ):
        op.drop_table(table)
    # The vector extension is left installed: other databases or schemas may use it.
