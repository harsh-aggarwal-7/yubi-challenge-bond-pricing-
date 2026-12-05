FROM python:3.12.5-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    NUMBA_CACHE_DIR=/tmp/numba_cache

WORKDIR /app

RUN mkdir -p /tmp/numba_cache && chmod 777 /tmp/numba_cache

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml Makefile README.md SUBMISSION.md ./
COPY data/ ./data/
COPY src/ ./src/
COPY tests/ ./tests/

EXPOSE 8000

# Default one-command execution: verifies invariants, prices sample portfolio, and runs throughput benchmarks
ENTRYPOINT ["python", "-m", "src.cli"]
CMD ["run", "--input", "data/sample_bonds.json"]
