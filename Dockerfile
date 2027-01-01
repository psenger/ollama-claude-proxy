FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Install dependencies first for better layer caching
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy source and install the package
COPY src/ ./src/
RUN uv sync --frozen --no-dev

# Run as a non-root user
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 11434

HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
  CMD python -c "import os, urllib.request; port = os.getenv('FLASK_PORT', '11434'); urllib.request.urlopen(f'http://localhost:{port}/')" || exit 1

CMD ["uv", "run", "--no-sync", "ollama-claude-proxy"]
