"""Unit tests for the Voight model provider."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from openspace.host_detection import build_llm_kwargs, resolver

VOIGHT_BASE = "https://gateway.voight.xyz/v1"
MODEL = "voight/qwen/qwen3.8-27b"
SENT = "openai/qwen/qwen3.8-27b"


@pytest.fixture(autouse=True)
def isolated_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Hide the developer's keys, .env files, and host-agent configs."""
    monkeypatch.setattr(resolver, "_env_loaded", True)
    names = {name for group in resolver._PROVIDER_NATIVE_ENV_VARS.values() for name in group}
    names |= {
        "TRUSTEDROUTER_API_KEY",
        "VOIGHT_API_KEY",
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


def test_env_key_routes_to_voight(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOIGHT_API_KEY", "vk-key")

    assert build_llm_kwargs(MODEL) == (SENT, {"api_key": "vk-key", "api_base": VOIGHT_BASE})


def test_generic_overrides_do_not_change_the_route(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOIGHT_API_KEY", "vk-key")
    monkeypatch.setenv("OPENSPACE_LLM_API_KEY", "generic-key")
    monkeypatch.setenv("OPENSPACE_LLM_API_BASE", "http://127.0.0.1:9000/v1")
    monkeypatch.setenv("OPENSPACE_LLM_CONFIG", '{"api_key":"other"}')

    assert build_llm_kwargs(MODEL) == (SENT, {"api_key": "vk-key", "api_base": VOIGHT_BASE})


@pytest.mark.parametrize("model", ["voight/", "voight/qwen3.8-27b", "voight//model", "voight/qwen/"])
def test_incomplete_model_id(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    monkeypatch.setenv("VOIGHT_API_KEY", "vk-key")
    with pytest.raises(ValueError, match="Expected voight/<vendor>/<model>$"):
        build_llm_kwargs(model)


def test_missing_key_never_uses_another_providers_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("TRUSTEDROUTER_API_KEY", "tr-key")
    monkeypatch.setenv("OPENSPACE_LLM_API_KEY", "generic-key")
    _write_nanobot(
        tmp_path,
        {"openrouter": {"apiKey": "or-key"}, "trustedrouter": {"apiKey": "nano-tr"}},
        provider="trustedrouter",
    )
    _write_openclaw(tmp_path, {"TRUSTEDROUTER_API_KEY": "claw-tr"})

    with pytest.raises(ValueError, match="VOIGHT_API_KEY"):
        build_llm_kwargs(MODEL)


@pytest.mark.parametrize("provider", ["auto", "voight", "trustedrouter", "openrouter"])
def test_nanobot_key(tmp_path: Path, provider: str) -> None:
    _write_nanobot(
        tmp_path,
        {
            "openrouter": {"apiKey": "or-key"},
            "trustedrouter": {"apiKey": "tr-key"},
            "voight": {"apiKey": "nano-key", "apiBase": "https://example.org"},
        },
        provider=provider,
    )

    assert build_llm_kwargs(MODEL) == (SENT, {"api_key": "nano-key", "api_base": VOIGHT_BASE})


def test_nanobot_default_provider_adds_prefix(tmp_path: Path) -> None:
    _write_nanobot(tmp_path, {"voight": {"apiKey": "nano-key"}}, provider="voight")

    assert build_llm_kwargs("qwen/qwen3.8-27b") == (
        SENT,
        {"api_key": "nano-key", "api_base": VOIGHT_BASE},
    )


def test_nanobot_selection_without_a_local_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_nanobot(tmp_path, {"openrouter": {"apiKey": "or-key"}}, model=MODEL)
    with pytest.raises(ValueError, match="VOIGHT_API_KEY"):
        build_llm_kwargs("")

    monkeypatch.setenv("VOIGHT_API_KEY", "vk-key")
    assert build_llm_kwargs("") == (SENT, {"api_key": "vk-key", "api_base": VOIGHT_BASE})


def test_openclaw_key(tmp_path: Path) -> None:
    _write_openclaw(
        tmp_path, {"TRUSTEDROUTER_API_KEY": "tr-key", "VOIGHT_API_KEY": "claw-key"}
    )

    assert build_llm_kwargs(MODEL) == (SENT, {"api_key": "claw-key", "api_base": VOIGHT_BASE})


@pytest.mark.parametrize("model", ["", "anthropic/claude-sonnet-4.5", "unknown/model"])
def test_dedicated_key_is_never_a_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    _write_nanobot(tmp_path, {"voight": {"apiKey": "nano-key"}})
    _write_openclaw(tmp_path, {"VOIGHT_API_KEY": "claw-key"})
    monkeypatch.setenv("VOIGHT_API_KEY", "vk-key")

    assert build_llm_kwargs(model) == (model or resolver._DEFAULT_MODEL, {})
