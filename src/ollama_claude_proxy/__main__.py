"""Module entry point for running the Ollama to Claude proxy server."""

from ollama_claude_proxy.proxy import (
    ANTHROPIC_API_KEY,
    FLASK_PORT,
    LOG_LEVEL,
    OLLAMA_TO_CLAUDE_MAPPING,
    app,
    proxy_logger,
)


def main() -> None:
    proxy_logger.info("=" * 60)
    proxy_logger.info("STARTING OLLAMA-TO-CLAUDE PROXY SERVER")
    proxy_logger.info("=" * 60)
    proxy_logger.info("Server configuration:")
    proxy_logger.info(f"  - Port: {FLASK_PORT}")
    proxy_logger.info(f"  - Log level: {LOG_LEVEL}")
    proxy_logger.info(f"  - Available models: {len(OLLAMA_TO_CLAUDE_MAPPING)}")
    proxy_logger.info(f"  - Model list: {', '.join(OLLAMA_TO_CLAUDE_MAPPING.keys())}")
    proxy_logger.info(f"  - Claude API: {'Connected' if ANTHROPIC_API_KEY else 'Not configured'}")
    proxy_logger.info("=" * 60)

    try:
        app.run(
            host="0.0.0.0",
            port=FLASK_PORT,
            debug=False,
            threaded=True,
        )
    except Exception as e:
        proxy_logger.error(f"Failed to start server: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
