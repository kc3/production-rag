"""Daily usage: questions sent to the models per UTC day, for the site-wide limit.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-15

Separate from query_log: a question is counted before the models are called, so ones
that fail midway still count, and the check is a single atomic upsert.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "daily_usage",
        sa.Column("day", sa.Date, primary_key=True),
        sa.Column("questions", sa.Integer, nullable=False),
    )


def downgrade() -> None:
    op.drop_table("daily_usage")
