FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TEMPORAL_RAG_DATABASE_URL=sqlite:////data/temporal_rag.db \
    TEMPORAL_RAG_SEED_ON_STARTUP=true \
    TEMPORAL_RAG_SEED_PATH=/app/data/sample_timeline.json

WORKDIR /app

RUN useradd --create-home --uid 10001 app \
    && mkdir -p /data \
    && chown app:app /data

COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data

RUN pip install --no-cache-dir .

USER app
EXPOSE 8000

CMD ["uvicorn", "temporal_rag.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
