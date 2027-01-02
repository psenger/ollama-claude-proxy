import importlib
import json
import os
from unittest.mock import MagicMock, patch

import pytest
import requests

# Ensure ANTHROPIC_API_KEY is set before importing the proxy module
os.environ.setdefault("ANTHROPIC_API_KEY", "sk-test-key-1234567890")

import ollama_claude_proxy.proxy as proxy_module
from ollama_claude_proxy.proxy import (
    OLLAMA_TO_CLAUDE_MAPPING,
    ChatOptions,
    ClaudeProvider,
    Message,
    app,
)


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


@pytest.fixture
def provider():
    return ClaudeProvider(api_key="sk-test-key-1234567890")


def _make_mock_response(status_code=200, json_data=None, text="", json_error=None):
    mock_resp = MagicMock()
    mock_resp.status_code = status_code
    mock_resp.headers = {"Content-Type": "application/json"}
    mock_resp.text = text
    if json_error is not None:
        mock_resp.json.side_effect = json_error
    else:
        mock_resp.json.return_value = json_data or {}
    if status_code >= 400:
        mock_resp.raise_for_status.side_effect = requests.exceptions.HTTPError(
            f"{status_code} Error", response=mock_resp
        )
    else:
        mock_resp.raise_for_status.return_value = None
    return mock_resp


def test_missing_api_key_raises_value_error(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY environment variable is required"):
        importlib.reload(proxy_module)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-key-1234567890")
    importlib.reload(proxy_module)


def test_health_check(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.get_data(as_text=True) == "Ollama is running"


def test_get_tags(client):
    resp = client.get("/api/tags")
    assert resp.status_code == 200
    data = resp.get_json()
    assert "models" in data
    assert len(data["models"]) == len(OLLAMA_TO_CLAUDE_MAPPING)
    names = {m["name"] for m in data["models"]}
    assert names == set(OLLAMA_TO_CLAUDE_MAPPING.keys())
    opus = next(m for m in data["models"] if "opus" in m["name"])
    sonnet = next(m for m in data["models"] if "sonnet" in m["name"])
    assert opus["details"]["parameter_size"] == "400B"
    assert sonnet["details"]["parameter_size"] == "200B"


def test_get_tags_error(client):
    with patch.object(proxy_module.claude_provider, "get_models", side_effect=RuntimeError("boom")):
        resp = client.get("/api/tags")
    assert resp.status_code == 500
    assert resp.get_json()["error"] == "boom"


def test_show_model_sonnet_and_opus(client):
    resp_sonnet = client.post("/api/show", json={"name": "claude-sonnet"})
    assert resp_sonnet.status_code == 200
    data_sonnet = resp_sonnet.get_json()
    assert data_sonnet["details"]["parameter_size"] == "200B"
    assert data_sonnet["model_info"]["general.parameter_count"] == 200_000_000_000

    resp_opus = client.post("/api/show", json={"name": "claude-opus"})
    assert resp_opus.status_code == 200
    data_opus = resp_opus.get_json()
    assert data_opus["details"]["parameter_size"] == "400B"
    assert data_opus["model_info"]["general.parameter_count"] == 400_000_000_000


def test_show_model_missing_name(client):
    resp = client.post("/api/show", json={})
    assert resp.status_code == 400
    assert resp.get_json()["error"] == "Model name is required"


def test_show_model_error(client):
    with patch.object(proxy_module.claude_provider, "get_model_details", side_effect=RuntimeError("fail")):
        resp = client.post("/api/show", json={"name": "claude-sonnet"})
    assert resp.status_code == 500
    assert resp.get_json()["error"] == "fail"


def test_chat_success_with_system_and_debug_logging(client, monkeypatch):
    monkeypatch.setattr(proxy_module, "LOG_LEVEL", "DEBUG")
    long_text = "x" * 250
    mock_resp = _make_mock_response(
        status_code=200,
        json_data={
            "content": [{"text": long_text}],
            "usage": {"input_tokens": 12, "output_tokens": 34},
        },
    )
    with patch.object(proxy_module.claude_provider.session, "post", return_value=mock_resp) as mock_post:
        resp = client.post(
            "/api/chat",
            json={
                "model": "claude-sonnet",
                "messages": [
                    {"role": "system", "content": "s" * 150},
                    {"role": "user", "content": "u" * 150},
                ],
                "options": {"temperature": 0.5, "top_p": 0.8, "max_tokens": 512},
            },
        )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["model"] == "claude-sonnet"
    assert data["message"] == {"role": "assistant", "content": long_text}
    assert data["prompt_eval_count"] == 12
    assert data["eval_count"] == 34
    assert data["done"] is True

    sent_payload = mock_post.call_args.kwargs["json"]
    assert sent_payload["model"] == "claude-sonnet-4-6"
    assert sent_payload["system"] == "s" * 150
    assert sent_payload["max_tokens"] == 512
    assert sent_payload["messages"] == [{"role": "user", "content": "u" * 150}]


def test_chat_success_empty_content(client):
    mock_resp = _make_mock_response(status_code=200, json_data={"content": [], "usage": {}})
    with patch.object(proxy_module.claude_provider.session, "post", return_value=mock_resp):
        resp = client.post(
            "/api/chat",
            json={"model": "claude-opus", "messages": [{"role": "user", "content": "hi"}]},
        )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["message"]["content"] == ""


def test_chat_missing_body(client):
    resp = client.post("/api/chat", data="null", content_type="application/json")
    assert resp.status_code == 400
    assert resp.get_json()["error"] == "Request body is required"


def test_chat_invalid_json_logs_gracefully(client):
    resp = client.post("/api/chat", data="{not-json", content_type="application/json")
    assert resp.status_code == 500


def test_chat_timeout_returns_504(client):
    with patch.object(
        proxy_module.claude_provider.session,
        "post",
        side_effect=requests.exceptions.Timeout("timed out"),
    ):
        resp = client.post(
            "/api/chat",
            json={"model": "claude-sonnet", "messages": [{"role": "user", "content": "hi"}]},
        )
    assert resp.status_code == 504
    assert "Request timeout" in resp.get_json()["error"]


def test_chat_http_error_json_body_returns_502(client):
    mock_resp = _make_mock_response(status_code=401, json_data={"error": {"message": "bad key"}})
    with patch.object(proxy_module.claude_provider.session, "post", return_value=mock_resp):
        resp = client.post(
            "/api/chat",
            json={"model": "claude-sonnet", "messages": [{"role": "user", "content": "hi"}]},
        )
    assert resp.status_code == 502
    assert "Claude API error" in resp.get_json()["error"]


def test_chat_http_error_non_json_body_returns_502(client):
    mock_resp = _make_mock_response(
        status_code=503,
        text="Service Unavailable",
        json_error=json.JSONDecodeError("err", "doc", 0),
    )
    with patch.object(proxy_module.claude_provider.session, "post", return_value=mock_resp):
        resp = client.post(
            "/api/chat",
            json={"model": "claude-sonnet", "messages": [{"role": "user", "content": "hi"}]},
        )
    assert resp.status_code == 502


def test_chat_request_exception_returns_502(client):
    with patch.object(
        proxy_module.claude_provider.session,
        "post",
        side_effect=requests.exceptions.ConnectionError("refused"),
    ):
        resp = client.post(
            "/api/chat",
            json={"model": "claude-sonnet", "messages": [{"role": "user", "content": "hi"}]},
        )
    assert resp.status_code == 502
    assert "Claude API error" in resp.get_json()["error"]


def test_provider_parse_error_raises_key_error(provider):
    mock_resp = _make_mock_response(status_code=200, json_data={"content": [{}], "usage": {}})
    with patch.object(provider.session, "post", return_value=mock_resp):
        with pytest.raises(KeyError):
            provider.chat(
                messages=[Message(role="user", content="hi")],
                options=ChatOptions(),
                model="claude-sonnet",
            )


def test_not_found_handler(client):
    resp = client.get("/does-not-exist")
    assert resp.status_code == 404
    assert resp.get_json()["error"] == "Endpoint not found"


def test_internal_error_handler(client):
    with app.test_request_context("/"):
        body, status = proxy_module.internal_error(RuntimeError("internal"))
    assert status == 500
    assert body.get_json()["error"] == "Internal server error"


def test_debug_logging_short_response_json(client, monkeypatch):
    monkeypatch.setattr(proxy_module, "LOG_LEVEL", "DEBUG")
    resp = client.post("/api/show", json={"name": "claude-sonnet"})
    assert resp.status_code == 200


def test_debug_logging_long_response_json(client, monkeypatch):
    monkeypatch.setattr(proxy_module, "LOG_LEVEL", "DEBUG")
    resp = client.get("/api/tags")
    assert resp.status_code == 200


def test_get_version(client):
    resp = client.get("/api/version")
    assert resp.status_code == 200
    assert resp.get_json() == {"version": "0.14.0"}


def test_show_model_accepts_model_key_and_capabilities(client):
    resp = client.post("/api/show", json={"model": "claude-sonnet-4.6"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["name"] == "claude-sonnet-4-6"
    assert data["capabilities"] == ["completion", "tools", "vision"]
    assert data["model_info"]["claude.context_length"] == 1000000


def test_show_model_missing_body(client):
    resp = client.post("/api/show", data="null", content_type="application/json")
    assert resp.status_code == 400
    assert resp.get_json()["error"] == "Model name is required"


def test_custom_anthropic_base_url():
    custom = ClaudeProvider(api_key="sk-test-key-1234567890", base_url="http://localhost:8787/v1/")
    assert custom.base_url == "http://localhost:8787/v1"


def test_generate_success(client):
    mock_resp = _make_mock_response(
        status_code=200,
        json_data={
            "content": [{"text": "hello back"}],
            "usage": {"input_tokens": 5, "output_tokens": 2},
        },
    )
    with patch.object(proxy_module.claude_provider.session, "post", return_value=mock_resp) as mock_post:
        resp = client.post("/api/generate", json={"model": "claude-opus-4.8", "prompt": "hi"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["response"] == "hello back"
    assert data["done"] is True
    assert data["prompt_eval_count"] == 5
    assert data["eval_count"] == 2
    sent_payload = mock_post.call_args.kwargs["json"]
    assert sent_payload["model"] == "claude-opus-4-8"
    assert sent_payload["max_tokens"] == 128000


def test_generate_missing_body(client):
    resp = client.post("/api/generate", data="null", content_type="application/json")
    assert resp.status_code == 400
    assert resp.get_json()["error"] == "Request body is required"


def test_generate_error_handlers(client):
    with patch.object(
        proxy_module.claude_provider.session,
        "post",
        side_effect=requests.exceptions.Timeout("slow"),
    ):
        assert client.post("/api/generate", json={"prompt": "hi"}).status_code == 504

    mock_http_err = _make_mock_response(status_code=500, json_data={"error": "bad"})
    with patch.object(proxy_module.claude_provider.session, "post", return_value=mock_http_err):
        assert client.post("/api/generate", json={"prompt": "hi"}).status_code == 502

    with patch.object(
        proxy_module.claude_provider.session,
        "post",
        side_effect=requests.exceptions.ConnectionError("down"),
    ):
        assert client.post("/api/generate", json={"prompt": "hi"}).status_code == 502

    with patch.object(proxy_module.claude_provider, "chat", side_effect=RuntimeError("boom")):
        assert client.post("/api/generate", json={"prompt": "hi"}).status_code == 500
