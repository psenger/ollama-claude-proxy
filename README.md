<div align="center">

<img src="./docs/assets/ollama-claude-proxy-banner.svg" alt="ollama-claude-proxy banner" width="100%" />

# ollama-claude-proxy

**Use Anthropic Claude models through any Ollama-compatible IDE plugin or tool.**

[![CI](https://github.com/psenger/ollama-claude-proxy/actions/workflows/ci.yml/badge.svg)](https://github.com/psenger/ollama-claude-proxy/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/psenger/ollama-claude-proxy)](https://github.com/psenger/ollama-claude-proxy/releases/latest)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](./LICENSE)

[Quick start](#quick-start) • [Endpoints](#supported-endpoints) • [Model mappings](#model-mappings) • [Docker](#docker) • [Contributing](./CONTRIBUTING.md)

</div>

---

`ollama-claude-proxy` is a lightweight Flask proxy that exposes core Ollama HTTP
endpoints (`/`, `/api/tags`, `/api/show`, `/api/chat`) and translates requests
and responses to Anthropic's Claude Messages API. Point your existing Ollama
plugin or local script at `http://localhost:11434` and keep working without code
changes.

## Prerequisites

- Python **3.10+**
- [`uv`](https://docs.astral.sh/uv/) (recommended)
- An [Anthropic API key](https://console.anthropic.com/)

## Quick start

```bash
git clone https://github.com/psenger/ollama-claude-proxy.git
cd ollama-claude-proxy
uv sync
export ANTHROPIC_API_KEY="your-anthropic-api-key"
uv run ollama-claude-proxy
```

On Windows PowerShell:

```powershell
$env:ANTHROPIC_API_KEY="your-anthropic-api-key"
uv run ollama-claude-proxy
```

Test that the proxy is running:

```bash
curl http://localhost:11434/
curl http://localhost:11434/api/tags
```

## Supported endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Health check (returns `Ollama is running`) |
| `GET` | `/api/version` | Returns an Ollama-compatible API version for client discovery |
| `GET` | `/api/tags` | Lists available model aliases in Ollama format |
| `POST` | `/api/show` | Returns model metadata and capabilities (`model` or `name` key) |
| `POST` | `/api/generate` | Single-turn generation (non-streaming JSON response) |
| `POST` | `/api/chat` | Forwards chat completions to Anthropic Claude API (non-streaming JSON response) |

> **Note:** Streaming (`"stream": true`) is not yet implemented — `/api/chat`
> and `/api/generate` always return a single JSON response with `"done": true`.

## Model mappings

Defined in `OLLAMA_TO_CLAUDE_MAPPING` in
[`src/ollama_claude_proxy/proxy.py`](./src/ollama_claude_proxy/proxy.py):

| Ollama model name | Claude model ID | Default max tokens |
| --- | --- | --- |
| `claude-sonnet-4.6` | `claude-sonnet-4-6` | `64000` |
| `claude-opus-4.8` | `claude-opus-4-8` | `128000` |
| `claude-sonnet` | `claude-sonnet-4-6` | `64000` |
| `claude-opus` | `claude-opus-4-8` | `128000` |

> **Note:** Unmapped model names are passed through directly to the Anthropic
> API, so you can request newer Claude model IDs without editing the mapping
> table.

## Usage

### Chat completion

```bash
curl -X POST http://localhost:11434/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "Explain quantum computing in simple terms."}
    ],
    "options": {
      "temperature": 0.7,
      "top_p": 0.9,
      "max_tokens": 1000
    }
  }'
```

### Model details

```bash
curl -X POST http://localhost:11434/api/show \
  -H "Content-Type: application/json" \
  -d '{"name": "claude-sonnet"}'
```

### IDE plugins

Configure your Ollama-compatible client or IDE plugin (for example, JetBrains
Ollama plugins, VS Code Ollama extensions, or `Ollama.nvim`) with base URL:

```text
http://localhost:11434
```

## Configuration

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `ANTHROPIC_API_KEY` | Yes | — | Your Anthropic API key |
| `ANTHROPIC_BASE_URL` | No | `https://api.anthropic.com/v1` | Upstream Anthropic-compatible API base URL (e.g. a Headroom proxy) |
| `FLASK_PORT` | No | `11434` | Port the Flask server listens on |
| `LOG_LEVEL` | No | `INFO` | Python logging level (e.g. `INFO`, `DEBUG`) |

> **Security note:** This proxy does not implement client authentication or rate
> limiting. Run it on `localhost` or a trusted private network. See
> [SECURITY.md](./SECURITY.md) for details and vulnerability reporting.

## Docker

Build and run using [`Dockerfile`](./Dockerfile) (Python 3.12-slim, locked
`uv` dependencies, non-root user, built-in `HEALTHCHECK`):

```bash
docker build -t ollama-claude-proxy .
docker run --rm -p 127.0.0.1:11434:11434 \
  -e ANTHROPIC_API_KEY="your-anthropic-api-key" \
  ollama-claude-proxy
```

> If Ollama is already running on port `11434`, pass a different port via
> `FLASK_PORT` (for example `-e FLASK_PORT=11435 -p 127.0.0.1:11435:11435`).

## Development

```bash
uv run ruff check .
uv run pytest --cov=ollama_claude_proxy --cov-report=term-missing --cov-fail-under=90
```

Project layout:

```text
ollama-claude-proxy/
├── .github/                  # CODEOWNERS, workflows, templates, Dependabot
├── docs/assets/              # Banner and social preview assets (.svg, .png)
├── src/ollama_claude_proxy/  # Application package (__init__, __main__, proxy)
├── tests/                    # Unit tests (90% coverage gate)
├── CONTRIBUTING.md           # Workflow, branching, testing, and release guide
├── Dockerfile                # Container build definition
├── LICENSE                   # MIT License
├── SECURITY.md               # Security policy and reporting instructions
├── pyproject.toml            # Package metadata, deps, ruff/pytest/coverage config
└── uv.lock                   # Locked dependency graph
```

For branching, testing gates, and release steps, see
[CONTRIBUTING.md](./CONTRIBUTING.md). Pre-built wheel and source distributions
are published on [GitHub Releases](https://github.com/psenger/ollama-claude-proxy/releases).

## License

This project is licensed under the [MIT License](./LICENSE).

---

<div align="center">

**Bridge your existing Ollama workflow to Claude in seconds.**

[Report Bug](https://github.com/psenger/ollama-claude-proxy/issues/new?template=bug_report.yml) • [Request Feature](https://github.com/psenger/ollama-claude-proxy/issues/new?template=feature_request.yml) • [Security](./SECURITY.md)

</div>
