# syntax=docker/dockerfile:1
# Production image: the API, the Alembic migrations and the ingest jobs.
#
#   docker build -t production-rag .
#   docker run ... production-rag                                      # API on :8000
#   docker run ... production-rag python -m alembic upgrade head       # migrate
#   docker run ... production-rag python -m rag_app.ingest.embed       # ingest step
#
# Runtime dependencies only, at the versions in uv.lock. No PyTorch (the local
# reranker is the `local` extra), and no evaluation or test packages (`dev`).

FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
# --locked fails the build if uv.lock is out of date with pyproject.toml.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project

FROM python:3.12-slim
RUN useradd --create-home --uid 10001 app \
    && install -d -o app -g app /app /app/data
WORKDIR /app
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1
COPY --from=build /app/.venv ./.venv
# pyproject.toml holds the Alembic config. The corpus manifest is baked in so the
# ingest job can run on ECS; filings are read from RAG_RAW_STORE.
COPY --chown=app:app pyproject.toml ./
COPY --chown=app:app data/corpus.yaml ./data/corpus.yaml
COPY --chown=app:app migrations ./migrations
COPY --chown=app:app src ./src
USER app
EXPOSE 8000
CMD ["uvicorn", "rag_app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
