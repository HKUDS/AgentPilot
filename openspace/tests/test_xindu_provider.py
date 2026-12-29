"""The Xindu chat route only uses credentials selected for Xindu."""

import json

import pytest

from openspace.cloud.embedding import resolve_embedding_api
from openspace.host_detection import build_llm_kwargs, resolver

MODEL = "xindu/gpt-6.3-astra"
BASE = "https://xindu.xyz/v1"


@pytest.fixture(autouse=True)
def isolated_host(monkeypatch, tmp_path):
    monkeypatch.setattr(resolver, "_env_loaded", True)
    for name in (
        "OPENSPACE_LLM_API_BASE",
        "OPENSPACE_LLM_API_KEY",
        "OPENSPACE_LLM_CONFIG",
        "OPENSPACE_LLM_EXTRA_HEADERS",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "OR_API_KEY",
        "XINDU_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NANOBOT_CONFIG_PATH", str(tmp_path / "nanobot.json"))
    monkeypatch.setenv("OPENCLAW_CONFIG_PATH", str(tmp_path / "openclaw.json"))


@pytest.mark.parametrize(
    "model", ["gpt-6.3-astra", "claude-opus-5-6", "gemini-4-argon"]
)
def test_dedicated_key_and_bare_model_id(monkeypatch, model):
    monkeypatch.setenv("XINDU_API_KEY", " dedicated ")
    monkeypatch.setenv("OPENSPACE_LLM_API_KEY", "generic")
    monkeypatch.setenv("OPENSPACE_LLM_API_BASE", "https://example.invalid")
    monkeypatch.setenv("OPENSPACE_LLM_EXTRA_HEADERS", '{"X-Key":"other"}')
    monkeypatch.setenv("OPENSPACE_LLM_CONFIG", '{"api_key":"override"}')
    assert build_llm_kwargs(f"xindu/{model}") == (
        f"openai/{model}",
        {"api_key": "dedicated", "api_base": BASE},
    )


def test_missing_key_does_not_fall_back(monkeypatch, tmp_path):
    monkeypatch.setenv("XINDU_API_KEY", "  ")
    monkeypatch.setenv("OPENAI_API_KEY", "openai")
    monkeypatch.setenv("OPENSPACE_LLM_API_KEY", "generic")
    (tmp_path / "nanobot.json").write_text(
        json.dumps({"providers": {"openrouter": {"apiKey": "other"}}})
    )
    with pytest.raises(ValueError, match="XINDU_API_KEY"):
        build_llm_kwargs(MODEL)


@pytest.mark.parametrize(
    "model,provider", [(MODEL, "openrouter"), ("gpt-6.3-astra", "xindu")]
)
def test_host_key_priority(tmp_path, monkeypatch, model, provider):
    host = {
        "agents": {"defaults": {"model": model, "provider": provider}},
        "providers": {"openrouter": {"apiKey": "other"}},
    }
    path = tmp_path / "nanobot.json"
    path.write_text(json.dumps(host))
    with pytest.raises(ValueError, match="XINDU_API_KEY"):
        build_llm_kwargs("")

    def selected_key():
        resolved, kwargs = build_llm_kwargs("")
        assert resolved == "openai/gpt-6.3-astra"
        assert kwargs["api_base"] == BASE
        return kwargs["api_key"]

    (tmp_path / "openclaw.json").write_text(
        json.dumps({"env": {"vars": {"XINDU_API_KEY": "claw"}}})
    )
    assert selected_key() == "claw"
    host["providers"]["xindu"] = {
        "apiKey": "nano",
        "apiBase": "https://example.invalid",
    }
    path.write_text(json.dumps(host))
    assert selected_key() == "nano"
    monkeypatch.setenv("XINDU_API_KEY", "process")
    assert selected_key() == "process"


def test_key_alone_does_not_enable_chat_or_embeddings(monkeypatch, tmp_path):
    monkeypatch.setenv("XINDU_API_KEY", "dedicated")
    (tmp_path / "nanobot.json").write_text(
        json.dumps({"providers": {"xindu": {"apiKey": "nano"}}})
    )
    (tmp_path / "openclaw.json").write_text(
        json.dumps({"env": {"vars": {"XINDU_API_KEY": "claw"}}})
    )
    assert build_llm_kwargs("") == (resolver._DEFAULT_MODEL, {})
    assert resolve_embedding_api()[0] is None
    with pytest.raises(ValueError, match="xindu/"):
        build_llm_kwargs("xindu/")


@pytest.mark.parametrize(
    "model,forced", [(MODEL, "trustedrouter"), ("trustedrouter/auto", "xindu")]
)
def test_explicit_prefix_beats_the_other_gateway(tmp_path, model, forced):
    gateway = model.split("/", 1)[0]
    host = {
        "agents": {"defaults": {"provider": forced}},
        "providers": {forced: {"apiKey": "wrong"}},
    }
    path = tmp_path / "nanobot.json"
    path.write_text(json.dumps(host))
    with pytest.raises(ValueError, match=f"{gateway.upper()}_API_KEY"):
        build_llm_kwargs(model)

    host["providers"][gateway] = {"apiKey": "selected"}
    path.write_text(json.dumps(host))
    _, kwargs = build_llm_kwargs(model)
    assert kwargs["api_key"] == "selected"
