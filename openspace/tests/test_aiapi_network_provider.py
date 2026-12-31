"""Unit tests for the AI API (aiapi.network) model provider."""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from openspace.host_detection import build_llm_kwargs, nanobot, resolver
from openspace.llm.client import LLMClient

API_BASE = "https://api.aiapi.network/v1"
MODEL = "aiapi-network/deepseek-v4.1-flash"
SENT = "openai/deepseek-v4.1-flash"


@pytest.fixture(autouse=True)
def isolated_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Hide the developer's keys, .env files, and host-agent configs."""
    monkeypatch.setattr(resolver, "_env_loaded", True)
    names = {name for group in resolver._PROVIDER_NATIVE_ENV_VARS.values() for name in group}
    names |= {
        "AI_API_KEY",
        "TRUSTEDROUTER_API_KEY",
        "OPENSPACE_LLM_API_BASE",
        "OPENSPACE_LLM_API_KEY",
        "OPENSPACE_LLM_CONFIG",
        "OPENSPACE_LLM_EXTRA_HEADERS",
    }
    for name in names:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NANOBOT_CONFIG_PATH", str(tmp_path / "nanobot.json"))
    monkeypatch.setenv("OPENCLAW_CONFIG_PATH", str(tmp_path / "openclaw.json"))


def _write_nanobot(tmp_path: Path, providers: dict[str, Any], **defaults: str) -> None:
    config = {"providers": providers, "agents": {"defaults": defaults}}
    (tmp_path / "nanobot.json").write_text(json.dumps(config), encoding="utf-8")


def _write_openclaw(tmp_path: Path, env: dict[str, str]) -> None:
    config = {"env": {"vars": env}}
    (tmp_path / "openclaw.json").write_text(json.dumps(config), encoding="utf-8")


def test_env_key_routes_to_ai_api(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_API_KEY", "ai-key")
    monkeypatch.setenv("OPENSPACE_LLM_API_KEY", "generic-key")
    monkeypatch.setenv("OPENSPACE_LLM_API_BASE", "https://openrouter.ai/api/v1")

    assert build_llm_kwargs(MODEL) == (SENT, {"api_key": "ai-key", "api_base": API_BASE})


def test_missing_key_never_uses_another_providers_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("OPENSPACE_LLM_API_KEY", "generic-key")
    _write_nanobot(tmp_path, {"openrouter": {"apiKey": "or-key"}}, provider="openrouter")
    _write_openclaw(tmp_path, {"OPENSPACE_LLM_API_KEY": "claw-key"})

    with pytest.raises(ValueError, match="AI_API_KEY"):
        build_llm_kwargs(MODEL)


def test_incomplete_model_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_API_KEY", "ai-key")
    with pytest.raises(ValueError, match="aiapi-network/"):
        build_llm_kwargs("aiapi-network/")


@pytest.mark.parametrize("model", ["", "openrouter/anthropic/claude-sonnet-4.5"])
def test_key_alone_never_selects_ai_api(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model: str
) -> None:
    monkeypatch.setenv("AI_API_KEY", "ai-key")
    _write_nanobot(tmp_path, {"aiapi-network": {"apiKey": "nano-key"}})
    _write_openclaw(tmp_path, {"AI_API_KEY": "claw-key"})

    assert build_llm_kwargs(model) == (model or resolver._DEFAULT_MODEL, {})


def test_nanobot_key_and_forced_provider(tmp_path: Path) -> None:
    _write_nanobot(
        tmp_path,
        {"aiapi-network": {"apiKey": "nano-key", "apiBase": "https://example.org"}},
        provider="aiapi-network",
    )
    expected = (SENT, {"api_key": "nano-key", "api_base": API_BASE})

    assert build_llm_kwargs(MODEL) == expected
    assert build_llm_kwargs("deepseek-v4.1-flash") == expected


def test_nanobot_default_model_with_environment_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _write_nanobot(tmp_path, {"openrouter": {"apiKey": "or-key"}}, model=MODEL)
    monkeypatch.setenv("AI_API_KEY", "ai-key")

    assert build_llm_kwargs("") == (SENT, {"api_key": "ai-key", "api_base": API_BASE})


def test_openclaw_key(tmp_path: Path) -> None:
    _write_openclaw(tmp_path, {"OPENROUTER_API_KEY": "or-key", "AI_API_KEY": "claw-key"})

    assert build_llm_kwargs(MODEL) == (SENT, {"api_key": "claw-key", "api_base": API_BASE})


def test_openai_account_settings_are_not_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[dict[str, str]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["content-length"]))
            sent.append({name.lower(): value for name, value in self.headers.items()})
            message = {"role": "assistant", "content": "Hello"}
            body = json.dumps(
                {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "deepseek-v4.1-flash",
                    "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                }
            ).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}/v1"
    gateway = ("AI API (aiapi.network)", base, "AI_API_KEY")
    monkeypatch.setitem(nanobot.DEDICATED_GATEWAYS, "aiapi-network", gateway)
    monkeypatch.setattr(nanobot, "AIAPI_NETWORK_API_BASE", base)
    monkeypatch.setenv("AI_API_KEY", "ai-key")
    monkeypatch.setenv("OPENAI_ORG_ID", "org-other")
    monkeypatch.setenv("OPENAI_ORGANIZATION", "org-other")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-other")
    monkeypatch.setenv(
        "OPENAI_CUSTOM_HEADERS", "Authorization: Bearer other\nX-Other-Service: other"
    )
    model, kwargs = build_llm_kwargs(MODEL)
    client = LLMClient(model=model, **kwargs)
    try:
        # Two event loops, as the client may outlive the first one.
        for _ in range(2):
            asyncio.run(client.call_model([{"role": "user", "content": "Hi"}], streaming=False))
    finally:
        server.shutdown()
        server.server_close()

    assert len(sent) == 2
    for headers in sent:
        assert headers["authorization"] == "Bearer ai-key"
        assert not {"openai-organization", "openai-project", "x-other-service"} & headers.keys()
