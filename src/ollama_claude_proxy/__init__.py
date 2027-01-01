"""Ollama to Claude API Proxy package."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("ollama-claude-proxy")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"

__all__ = ["__version__"]
