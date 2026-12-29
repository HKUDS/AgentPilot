"""Unit tests for the MartLLM model provider (a dedicated gateway like TrustedRouter)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from openspace.host_detection import build_llm_kwargs, resolver

MARTLLM_BASE = "https://api.martllm.com/v1"
TRUSTEDROUTER_BASE = "https://api.trustedrouter.com/v1"
MODEL = "martllm/deepseek/deepseek-v4-flash"


@pytest.fixture(autouse=True)
def isolated_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Hide the developer's keys, .env files, and host-agent configs."""
    monkeypatch.setattr(resolver, "_env_loaded", True)
    names = {name for group in resolver._PROVIDER_NATIVE_ENV_VARS.values() for name in group}
    names |= {
        "OPENAI_BASE_URL",
        "MARTLLM_API_KEY",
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
        (MODEL, "openai/deepseek/deepseek-v4-flash"),
        ("martllm/moonshotai/kimi-k3", "openai/moonshotai/kimi-k3"),
        ("MartLLM/z-ai/glm-5", "openai/z-ai/glm-5"),
    ],
)
def test_env_key_routes_to_martllm(monkeypatch: pytest.MonkeyPatch, model: str, sent: str) -> None:
    monkeypatch.setenv("MARTLLM_API_KEY", "mart-key")

    assert build_llm_kwargs(model) == (sent, {"api_key": "mart-key", "api_base": MARTLLM_BASE})


def test_generic_overrides_do_not_change_the_route(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MARTLLM_API_KEY", "mart-key")
    monkeypatch.setenv("OPENSPACE_LLM_API_KEY", "explicit-key")
    monkeypatch.setenv("OPENSPACE_LLM_API_BASE", "http://127.0.0.1:9000/v1")
    monkeypatch.setenv(
        "OPENSPACE_LLM_CONFIG", '{"api_key":"other","api_base":"https://example.org"}'
    )

    _, kwargs = build_llm_kwargs(MODEL)

    assert kwargs == {"api_key": "mart-key", "api_base": MARTLLM_BASE}


@pytest.mark.parametrize("model", ["martllm/", "martllm//model", "martllm/deepseek/"])
def test_incomplete_model_id(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    monkeypatch.setenv("MARTLLM_API_KEY", "mart-key")
    with pytest.raises(ValueError, match="martllm/"):
        build_llm_kwargs(model)


def test_missing_key_never_uses_another_gateways_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("TRUSTEDROUTER_API_KEY", "tr-key")
    _write_nanobot(tmp_path, {"trustedrouter": {"apiKey": "nano-tr"}}, provider="trustedrouter")
    _write_openclaw(tmp_path, {"OPENSPACE_LLM_API_KEY": "generic-key"})

    with pytest.raises(ValueError, match="MARTLLM_API_KEY"):
        build_llm_kwargs(MODEL)


def test_martllm_key_is_not_used_for_trustedrouter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MARTLLM_API_KEY", "mart-key")
    with pytest.raises(ValueError, match="TRUSTEDROUTER_API_KEY"):
        build_llm_kwargs("trustedrouter/anthropic/claude-sonnet-5.5")

    monkeypatch.setenv("TRUSTEDROUTER_API_KEY", "tr-key")
    assert build_llm_kwargs("trustedrouter/anthropic/claude-sonnet-5.5") == (
        "openai/anthropic/claude-sonnet-5.5",
        {"api_key": "tr-key", "api_base": TRUSTEDROUTER_BASE},
    )


@pytest.mark.parametrize("provider", ["auto", "martllm", "openrouter"])
def test_nanobot_key(tmp_path: Path, provider: str) -> None:
    _write_nanobot(
        tmp_path,
        {"openrouter": {"apiKey": "or-key"}, "martllm": {"apiKey": "nano-key"}},
        provider=provider,
    )

    assert build_llm_kwargs(MODEL) == (
        "openai/deepseek/deepseek-v4-flash",
        {"api_key": "nano-key", "api_base": MARTLLM_BASE},
    )


def test_nanobot_default_provider_adds_prefix(tmp_path: Path) -> None:
    _write_nanobot(tmp_path, {"martllm": {"apiKey": "nano-key"}}, provider="martllm")

    resolved, kwargs = build_llm_kwargs("deepseek/deepseek-v4-flash")

    assert resolved == "openai/deepseek/deepseek-v4-flash"
    assert kwargs == {"api_key": "nano-key", "api_base": MARTLLM_BASE}


def test_nanobot_selection_without_a_local_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_nanobot(tmp_path, {"openrouter": {"apiKey": "or-key"}}, model=MODEL)
    with pytest.raises(ValueError, match="MARTLLM_API_KEY"):
        build_llm_kwargs("")

    monkeypatch.setenv("MARTLLM_API_KEY", "mart-key")
    assert build_llm_kwargs("") == (
        "openai/deepseek/deepseek-v4-flash",
        {"api_key": "mart-key", "api_base": MARTLLM_BASE},
    )


@pytest.mark.parametrize("model", ["", "anthropic/claude-sonnet-4.5", "unknown/model"])
def test_dedicated_key_is_never_a_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    _write_nanobot(tmp_path, {"martllm": {"apiKey": "nano-key"}})
    _write_openclaw(tmp_path, {"MARTLLM_API_KEY": "claw-key"})
    monkeypatch.setenv("MARTLLM_API_KEY", "mart-key")

    assert build_llm_kwargs(model) == (model or resolver._DEFAULT_MODEL, {})


def test_openclaw_key(tmp_path: Path) -> None:
    _write_openclaw(
        tmp_path,
        {
            "OPENROUTER_API_KEY": "or-key",
            "TRUSTEDROUTER_API_KEY": "tr-key",
            "MARTLLM_API_KEY": "claw-key",
            "OPENSPACE_LLM_API_KEY": "generic-key",
        },
    )

    _, kwargs = build_llm_kwargs(MODEL)

    assert kwargs == {"api_key": "claw-key", "api_base": MARTLLM_BASE}
