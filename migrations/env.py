"""Alembic environment.

The database URL comes from DATABASE_URL (the same variable the app uses), never
from a config file. A plain postgresql:// URL is switched to the psycopg 3 driver.

    DATABASE_URL=postgresql://rag:rag@localhost:5432/rag alembic upgrade head
"""

import logging
import os

from alembic import context
from sqlalchemy import create_engine, pool

logging.basicConfig(
    level=logging.INFO, format="%(levelname)-5.5s [%(name)s] %(message)s"
)
logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)


def database_url() -> str:
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit(
            "Set DATABASE_URL, e.g. postgresql://rag:rag@localhost:5432/rag"
        )
    if url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url.removeprefix("postgresql://")
    return url


def run_migrations_offline() -> None:
    """Print the SQL instead of running it: `alembic upgrade head --sql`."""
    context.configure(
        url=database_url(), literal_binds=True, dialect_opts={"paramstyle": "named"}
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = create_engine(database_url(), poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(connection=connection)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
