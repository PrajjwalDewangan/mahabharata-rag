# Ultra-slim zero-PyTorch, zero-external-DB Dockerfile (~210 MB, ~90 MB RAM)
# Works on Render Free (512 MB, no credit card), Railway, Fly.io, Cloud Run, or local Docker

FROM python:3.11-slim

WORKDIR /app

# Install minimal Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source + SQLite FTS5 (24.6 MB) + int8 vectors (10.2 MB)
COPY api/                         ./api/
COPY generation/                  ./generation/
COPY retrieval/                   ./retrieval/
COPY ui/                          ./ui/
COPY data/mahabharata_fts.db      ./data/mahabharata_fts.db
COPY data/embeddings_int8.npy     ./data/embeddings_int8.npy
COPY data/embeddings_scales.npy   ./data/embeddings_scales.npy

RUN useradd -m -u 1000 appuser && chown -R appuser /app
USER appuser

ENV ENVIRONMENT=production
ENV PORT=8000

EXPOSE 8000

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
