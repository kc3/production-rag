# API and evaluation image. Build: docker compose --profile api build
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install dependencies first so code-only changes reuse this layer.
COPY pyproject.toml ./
COPY src ./src
RUN pip install -e ".[dev]"

COPY eval ./eval
COPY tests ./tests

# data/ (filings and the naive index) is mounted at runtime, not baked in.
CMD ["uvicorn", "rag_app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
