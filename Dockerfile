FROM python:3.12.5-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    NUMBA_CACHE_DIR=/tmp/numba_cache

WORKDIR /app

# Install minimal system dependencies if needed
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --require-hashes=false -r requirements.txt

COPY pyproject.toml Makefile README.md SUBMISSION.md ./
COPY data/ ./data/
COPY src/ ./src/
COPY tests/ ./tests/

EXPOSE 8000

# Default one-command execution: verifies invariants, prices sample portfolio, and runs throughput benchmarks
ENTRYPOINT ["python", "-m", "src.cli"]
CMD ["run", "--input", "data/sample_bonds.json"]
