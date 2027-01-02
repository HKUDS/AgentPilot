"""Infron chat routes must preserve vendor IDs and isolate credentials."""

import json
from pathlib import Path

import pytest

from openspace.cloud.embedding import resolve_embedding_api
from openspace.host_detection import build_llm_kwargs, resolver
from openspace.services.runtime_support.cost import canonical_model_name

BASE = "https://llm.onerouter.pro/v1"
MODEL = "infron/qwen/qwen3.6-plus"


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(resolver, "_env_loaded", True)
    for keys in resolver._PROVIDER_NATIVE_ENV_VARS.values():
        for key in keys:
            monkeypatch.delenv(key, raising=False)
    for key in (
        "INFRON_API_KEY",
        "TRUSTEDROUTER_API_KEY",
        "OPENAI_BASE_URL",
        "OPENSPACE_LLM_API_KEY",
        "OPENSPACE_LLM_API_BASE",
        "OPENSPACE_LLM_EXTRA_HEADERS",
        "OPENSPACE_LLM_CONFIG",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("NANOBOT_CONFIG_PATH", str(tmp_path / "nanobot.json"))
    monkeypatch.setenv("OPENCLAW_CONFIG_PATH", str(tmp_path / "openclaw.json"))


def test_chat_only_strips_the_gateway_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFRON_API_KEY", "  chat-key  ")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "vendor-key")
    monkeypatch.setenv("OPENSPACE_LLM_API_KEY", "generic-key")
    monkeypatch.setenv("OPENSPACE_LLM_API_BASE", "https://example.org/v1")
    monkeypatch.setenv("OPENSPACE_LLM_CONFIG", '{"api_key":"other-key"}')
    monkeypatch.setenv("OPENSPACE_LLM_EXTRA_HEADERS", '{"Authorization":"other"}')
    model, kwargs = build_llm_kwargs(MODEL)
    assert model == "openai/qwen/qwen3.6-plus"
    assert kwargs == {"api_key": "chat-key", "api_base": BASE}
    assert canonical_model_name(model) == "qwen/qwen3.6-plus"


@pytest.mark.parametrize("suffix", ["", "qwen", "/model", "qwen/", "qwen/  ", "qwen//model"])
def test_infron_needs_a_full_catalog_id(monkeypatch: pytest.MonkeyPatch, suffix: str) -> None:
    monkeypatch.setenv("INFRON_API_KEY", "chat-key")
    with pytest.raises(ValueError, match="infron/<vendor>/<model>"):
        build_llm_kwargs(f"infron/{suffix}")


def test_no_generic_key_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("INFRON_API_KEY", "  ")
    monkeypatch.setenv("OPENAI_API_KEY", "other-key")
    monkeypatch.setenv("OPENSPACE_LLM_API_KEY", "generic-key")
    (tmp_path / "nanobot.json").write_text(
        json.dumps({"providers": {"openrouter": {"apiKey": "router-key"}}})
    )
    (tmp_path / "openclaw.json").write_text(
        json.dumps({"env": {"vars": {"DASHSCOPE_API_KEY": "vendor-key"}}})
    )
    with pytest.raises(ValueError, match="INFRON_API_KEY"):
        build_llm_kwargs(MODEL)


@pytest.mark.parametrize("has_nanobot_key", [False, True])
def test_host_selected_model_uses_dedicated_keys(tmp_path: Path, has_nanobot_key: bool) -> None:
    providers = {"openrouter": {"apiKey": "router-key"}}
    if has_nanobot_key:
        providers["infron"] = {"apiKey": "nano-key", "apiBase": "https://example.org"}
    (tmp_path / "nanobot.json").write_text(
        json.dumps({"providers": providers, "agents": {"defaults": {"model": MODEL}}})
    )
    (tmp_path / "openclaw.json").write_text(
        json.dumps({"env": {"vars": {"INFRON_API_KEY": "claw-key"}}})
    )
    assert build_llm_kwargs("") == (
        "openai/qwen/qwen3.6-plus",
        {"api_key": "nano-key" if has_nanobot_key else "claw-key", "api_base": BASE},
    )


def test_explicit_gateway_beats_an_unrelated_host_default(tmp_path: Path) -> None:
    config = {
        "agents": {"defaults": {"provider": "trustedrouter"}},
        "providers": {"infron": {"apiKey": "nano-key"}, "trustedrouter": {"apiKey": "other"}},
    }
    (tmp_path / "nanobot.json").write_text(json.dumps(config))
    assert build_llm_kwargs(MODEL)[1] == {"api_key": "nano-key", "api_base": BASE}


def test_forced_gateway_keeps_vendor_and_no_extra_headers(tmp_path: Path) -> None:
    config = {
        "agents": {"defaults": {"provider": "infron"}},
        "providers": {"infron": {"apiKey": "nano-key", "extraHeaders": {"Authorization": "other"}}},
    }
    (tmp_path / "nanobot.json").write_text(json.dumps(config))
    assert build_llm_kwargs("qwen/qwen3.6-plus") == (
        "openai/qwen/qwen3.6-plus",
        {"api_key": "nano-key", "api_base": BASE},
    )


def test_trustedrouter_still_keeps_native_ids(tmp_path: Path) -> None:
    config = {
        "agents": {"defaults": {"provider": "infron"}},
        "providers": {"infron": {"apiKey": "nano-key"}, "trustedrouter": {"apiKey": "other"}},
    }
    (tmp_path / "nanobot.json").write_text(json.dumps(config))
    assert build_llm_kwargs("trustedrouter/auto") == (
        "openai/trustedrouter/auto",
        {"api_key": "other", "api_base": "https://api.trustedrouter.com/v1"},
    )


def test_key_alone_never_selects_infron(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("INFRON_API_KEY", "chat-key")
    (tmp_path / "nanobot.json").write_text(
        json.dumps({"providers": {"infron": {"apiKey": "nano-key"}}})
    )
    (tmp_path / "openclaw.json").write_text(
        json.dumps({"env": {"vars": {"INFRON_API_KEY": "claw-key"}}})
    )
    assert build_llm_kwargs("") == (resolver._DEFAULT_MODEL, {})
    assert build_llm_kwargs("qwen/qwen3.6-plus") == ("qwen/qwen3.6-plus", {})
    assert resolve_embedding_api()[0] is None
