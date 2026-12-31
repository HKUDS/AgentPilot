"""Unit tests for the Atlas Cloud model provider."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from openspace.cloud import embedding
from openspace.host_detection import build_llm_kwargs, resolver

ATLASCLOUD_BASE = "https://api.atlascloud.ai/v1"
MODEL = "atlascloud/deepseek-ai/deepseek-v4-flash"
SENT = "openai/deepseek-ai/deepseek-v4-flash"


@pytest.fixture(autouse=True)
def isolated_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Hide the developer's keys, .env files, and host-agent configs."""
    monkeypatch.setattr(resolver, "_env_loaded", True)
    names = {name for group in resolver._PROVIDER_NATIVE_ENV_VARS.values() for name in group}
    names |= {
        "OPENAI_BASE_URL",
        "ATLASCLOUD_API_KEY",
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


@pytest.mark.parametrize(
    ("model", "sent"),
    [
        (MODEL, SENT),
        ("atlascloud/moonshotai/kimi-k3", "openai/moonshotai/kimi-k3"),
        ("Atlascloud/zai-org/glm-5.2", "openai/zai-org/glm-5.2"),
    ],
)
def test_env_key_routes_to_atlascloud(
    monkeypatch: pytest.MonkeyPatch, model: str, sent: str
) -> None:
    monkeypatch.setenv("ATLASCLOUD_API_KEY", "atlas-key")

    resolved, kwargs = build_llm_kwargs(model)

    assert resolved == sent
    assert kwargs == {"api_key": "atlas-key", "api_base": ATLASCLOUD_BASE}


def test_generic_overrides_do_not_change_the_route(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ATLASCLOUD_API_KEY", "atlas-key")
    monkeypatch.setenv("OPENSPACE_LLM_API_KEY", "explicit-key")
    monkeypatch.setenv("OPENSPACE_LLM_API_BASE", "http://127.0.0.1:9000/v1")
    monkeypatch.setenv("OPENSPACE_LLM_EXTRA_HEADERS", '{"Authorization":"other"}')
    monkeypatch.setenv("OPENSPACE_LLM_CONFIG", '{"api_key":"other","api_base":"https://example.org"}')

    _, kwargs = build_llm_kwargs(MODEL)

    assert kwargs == {"api_key": "atlas-key", "api_base": ATLASCLOUD_BASE}


@pytest.mark.parametrize("model", ["atlascloud/", "atlascloud//model", "atlascloud/openai/"])
def test_incomplete_model_id(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    monkeypatch.setenv("ATLASCLOUD_API_KEY", "atlas-key")
    with pytest.raises(ValueError, match="atlascloud/"):
        build_llm_kwargs(model)


def test_missing_key_never_uses_another_providers_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("TRUSTEDROUTER_API_KEY", "tr-key")
    _write_nanobot(
        tmp_path,
        {"openai": {"apiKey": "openai-key"}, "openrouter": {"apiKey": "or-key"}},
        provider="openai",
    )
    _write_openclaw(tmp_path, {"OPENSPACE_LLM_API_KEY": "generic-key"})
    monkeypatch.setenv("ATLASCLOUD_API_KEY", "  ")
    monkeypatch.setenv("OPENSPACE_LLM_CONFIG", '{"api_key":"other"}')

    with pytest.raises(ValueError, match="ATLASCLOUD_API_KEY"):
        build_llm_kwargs(MODEL)


@pytest.mark.parametrize("provider", ["auto", "atlascloud", "openrouter"])
def test_nanobot_key(tmp_path: Path, provider: str) -> None:
    _write_nanobot(
        tmp_path,
        {"openrouter": {"apiKey": "or-key"}, "atlascloud": {"apiKey": "nano-key"}},
        provider=provider,
    )

    resolved, kwargs = build_llm_kwargs(MODEL)

    assert resolved == SENT
    assert kwargs == {"api_key": "nano-key", "api_base": ATLASCLOUD_BASE}


def test_nanobot_default_provider_adds_prefix(tmp_path: Path) -> None:
    _write_nanobot(tmp_path, {"atlascloud": {"apiKey": "nano-key"}}, provider="atlascloud")

    resolved, kwargs = build_llm_kwargs("deepseek-ai/deepseek-v4-flash")

    assert resolved == SENT
    assert kwargs["api_key"] == "nano-key"


def test_nanobot_default_model_ignores_configured_base(tmp_path: Path) -> None:
    _write_nanobot(
        tmp_path,
        {
            "atlascloud": {
                "apiKey": "nano-key",
                "apiBase": "https://example.org",
                "extraHeaders": {"Authorization": "other"},
            }
        },
        model=MODEL,
    )
    assert build_llm_kwargs("") == (
        SENT,
        {"api_key": "nano-key", "api_base": ATLASCLOUD_BASE},
    )


@pytest.mark.parametrize("model", ["", "deepseek-ai/deepseek-v4-flash", "unknown/model"])
def test_dedicated_key_is_never_a_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    _write_nanobot(tmp_path, {"atlascloud": {"apiKey": "nano-key"}})
    _write_openclaw(tmp_path, {"ATLASCLOUD_API_KEY": "claw-key"})
    monkeypatch.setenv("ATLASCLOUD_API_KEY", "atlas-key")

    resolved, kwargs = build_llm_kwargs(model)

    assert resolved == (model or resolver._DEFAULT_MODEL)
    assert kwargs == {}


def test_nanobot_selection_without_a_local_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_nanobot(tmp_path, {"openrouter": {"apiKey": "or-key"}}, model=MODEL)
    with pytest.raises(ValueError, match="ATLASCLOUD_API_KEY"):
        build_llm_kwargs("")

    monkeypatch.setenv("ATLASCLOUD_API_KEY", "atlas-key")
    assert build_llm_kwargs("") == (
        SENT,
        {"api_key": "atlas-key", "api_base": ATLASCLOUD_BASE},
    )


def test_openclaw_key(tmp_path: Path) -> None:
    _write_openclaw(
        tmp_path,
        {
            "OPENROUTER_API_KEY": "or-key",
            "ATLASCLOUD_API_KEY": "claw-key",
            "OPENSPACE_LLM_API_KEY": "generic-key",
            "ATLASCLOUD_API_BASE": "https://example.org",
        },
    )

    _, kwargs = build_llm_kwargs(MODEL)

    assert kwargs == {"api_key": "claw-key", "api_base": ATLASCLOUD_BASE}


def test_other_providers_are_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("ATLASCLOUD_API_KEY", "atlas-key")
    model = "openrouter/anthropic/claude-sonnet-4.5"

    assert build_llm_kwargs(model) == (model, {"api_key": "or-key"})


def test_chat_key_does_not_enable_skill_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    monkeypatch.setenv("ATLASCLOUD_API_KEY", "atlas-key")
    urlopen = Mock()
    monkeypatch.setattr("urllib.request.urlopen", urlopen)

    assert embedding.generate_embedding("private skill") is None
    urlopen.assert_not_called()
