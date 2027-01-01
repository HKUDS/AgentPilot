"""Unit tests for the BF16.ai model provider."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from openspace.cloud import embedding
from openspace.host_detection import build_llm_kwargs, resolver
from openspace.llm.effort import (
    build_effort_request_params,
    get_effort_config,
    model_supports_effort,
)
from openspace.llm.thinking import (
    ThinkingConfig,
    build_thinking_request_params,
    get_model_max_output_tokens,
    supports_thinking,
    supports_thinking_with_tools,
)
from openspace.llm.types import TokenUsage
from openspace.services.runtime_support.cost import (
    canonical_model_name,
    get_model_cost_with_unknown,
    get_model_costs,
)

BF16_BASE = "https://api.bf16.ai/v1"
MODEL = "bf16/deepseek/deepseek-v4.1-flash-uncensored"


@pytest.fixture(autouse=True)
def isolated_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Hide the developer's keys, .env files, and host-agent configs."""
    monkeypatch.setattr(resolver, "_env_loaded", True)
    names = {
        name for group in resolver._PROVIDER_NATIVE_ENV_VARS.values() for name in group
    }
    names |= {
        "OPENAI_BASE_URL",
        "TRUSTEDROUTER_API_KEY",
        "BF16_API_KEY",
        "MINIMAX_API_BASE",
        "OPENSPACE_EFFORT_LEVEL",
        "OPENSPACE_NO_EFFORT_MODELS",
        "OPENSPACE_EFFORT_MODELS",
        "OPENSPACE_DISABLE_THINKING",
        "OPENSPACE_NO_THINKING_MODELS",
        "OPENSPACE_THINKING_MODELS",
        "OPENSPACE_DISABLE_ADAPTIVE_THINKING",
        "OPENSPACE_MAX_OUTPUT_TOKENS",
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
        (
            "bf16/deepseek/deepseek-v4.1-flash-uncensored",
            "openai/deepseek/deepseek-v4.1-flash-uncensored",
        ),
        (
            "bf16/deepseek/deepseek-v4.1-flash-uncensored-fast",
            "openai/deepseek/deepseek-v4.1-flash-uncensored-fast",
        ),
        (
            "bf16/moonshotai/kimi-k3.1-pro-uncensored",
            "openai/moonshotai/kimi-k3.1-pro-uncensored",
        ),
        (
            "bf16/qwen/qwen4-35b-a3b-uncensored",
            "openai/qwen/qwen4-35b-a3b-uncensored",
        ),
        (
            "bf16/zai-org/glm-5.3-flash-uncensored",
            "openai/zai-org/glm-5.3-flash-uncensored",
        ),
        (
            "bf16/zai-org/glm-5.3-uncensored",
            "openai/zai-org/glm-5.3-uncensored",
        ),
        (
            "bf16/zai-org/glm-5.4-uncensored",
            "openai/zai-org/glm-5.4-uncensored",
        ),
        ("bf16/auto", "openai/bf16/auto"),
        ("bf16/auto:fast", "openai/bf16/auto:fast"),
        ("bf16/auto:coding", "openai/bf16/auto:coding"),
        ("bf16/auto:reasoning", "openai/bf16/auto:reasoning"),
        ("bf16/bf16/auto", "openai/bf16/auto"),
        ("bf16/bf16/auto:coding", "openai/bf16/auto:coding"),
    ],
)
def test_env_key_routes_to_bf16(
    monkeypatch: pytest.MonkeyPatch, model: str, sent: str
) -> None:
    monkeypatch.setenv("BF16_API_KEY", "sk-bf16-v1-test")

    resolved, kwargs = build_llm_kwargs(model)

    assert resolved == sent
    assert kwargs == {
        "api_key": "sk-bf16-v1-test",
        "api_base": BF16_BASE,
    }


def test_env_key_ignores_api_base_of_another_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BF16_API_KEY", "sk-bf16-v1-test")
    monkeypatch.setenv("OPENSPACE_LLM_API_BASE", "https://openrouter.ai/api/v1")

    _, kwargs = build_llm_kwargs(MODEL)

    assert kwargs["api_base"] == BF16_BASE


def test_env_key_wins_over_a_generic_key_without_a_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENSPACE_LLM_API_KEY", "generic-key")
    with pytest.raises(ValueError, match="BF16_API_KEY"):
        build_llm_kwargs(MODEL)

    monkeypatch.setenv("BF16_API_KEY", "sk-bf16-v1-test")
    _, kwargs = build_llm_kwargs(MODEL)

    assert kwargs["api_key"] == "sk-bf16-v1-test"
    assert kwargs["api_base"] == BF16_BASE


def test_generic_overrides_do_not_change_the_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BF16_API_KEY", "sk-bf16-v1-test")
    monkeypatch.setenv("OPENSPACE_LLM_API_KEY", "explicit-key")
    monkeypatch.setenv("OPENSPACE_LLM_API_BASE", "http://127.0.0.1:9000/v1")
    monkeypatch.setenv("OPENSPACE_LLM_EXTRA_HEADERS", '{"Authorization":"other"}')
    monkeypatch.setenv(
        "OPENSPACE_LLM_CONFIG",
        '{"api_key":"other","api_base":"https://example.org","extra_headers":{"X-Key":"abc"}}',
    )

    _, kwargs = build_llm_kwargs(MODEL)

    assert kwargs == {"api_key": "sk-bf16-v1-test", "api_base": BF16_BASE}


@pytest.mark.parametrize("model", ["bf16/", "bf16//model", "bf16/deepseek/"])
def test_incomplete_model_id(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    monkeypatch.setenv("BF16_API_KEY", "sk-bf16-v1-test")
    with pytest.raises(ValueError, match="bf16/"):
        build_llm_kwargs(model)


def test_missing_key_never_uses_another_providers_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "deepseek-key")
    monkeypatch.setenv("TRUSTEDROUTER_API_KEY", "tr-key")
    _write_nanobot(
        tmp_path,
        {
            "deepseek": {"apiKey": "nano-ds-key"},
            "openrouter": {"apiKey": "or-key"},
            "trustedrouter": {"apiKey": "nano-tr-key"},
        },
        provider="deepseek",
    )
    _write_openclaw(tmp_path, {"OPENSPACE_LLM_API_KEY": "generic-key"})
    monkeypatch.setenv("BF16_API_KEY", "   ")
    monkeypatch.setenv("OPENSPACE_LLM_CONFIG", '{"api_key":"other"}')

    with pytest.raises(ValueError, match="BF16_API_KEY"):
        build_llm_kwargs(MODEL)


def test_minimax_model_does_not_export_bf16_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BF16_API_KEY", "sk-bf16-v1-test")

    resolved, _ = build_llm_kwargs("bf16/minimax/minimax-m3")

    assert resolved == "openai/minimax/minimax-m3"
    assert "MINIMAX_API_KEY" not in resolver.os.environ


@pytest.mark.parametrize("provider", ["auto", "bf16", "openrouter", "trustedrouter"])
def test_nanobot_key(tmp_path: Path, provider: str) -> None:
    _write_nanobot(
        tmp_path,
        {
            "openrouter": {"apiKey": "or-key"},
            "trustedrouter": {"apiKey": "tr-nano-key"},
            "bf16": {"apiKey": "bf16-nano-key"},
        },
        provider=provider,
    )

    resolved, kwargs = build_llm_kwargs(MODEL)

    assert resolved == "openai/deepseek/deepseek-v4.1-flash-uncensored"
    assert kwargs == {"api_key": "bf16-nano-key", "api_base": BF16_BASE}


def test_nanobot_default_provider_adds_prefix(tmp_path: Path) -> None:
    _write_nanobot(tmp_path, {"bf16": {"apiKey": "bf16-nano-key"}}, provider="bf16")

    resolved, kwargs = build_llm_kwargs("deepseek/deepseek-v4.1-flash-uncensored")

    assert resolved == "openai/deepseek/deepseek-v4.1-flash-uncensored"
    assert kwargs == {"api_key": "bf16-nano-key", "api_base": BF16_BASE}


def test_nanobot_default_model_uses_only_dedicated_credentials(tmp_path: Path) -> None:
    _write_nanobot(
        tmp_path,
        {
            "bf16": {
                "apiKey": "bf16-nano-key",
                "apiBase": "https://example.org",
                "extraHeaders": {"Authorization": "other"},
            }
        },
        model=MODEL,
    )

    assert build_llm_kwargs("") == (
        "openai/deepseek/deepseek-v4.1-flash-uncensored",
        {"api_key": "bf16-nano-key", "api_base": BF16_BASE},
    )


@pytest.mark.parametrize(
    "model",
    [
        "",
        "anthropic/claude-sonnet-4.5",
        "deepseek/deepseek-chat",
        "unknown/model",
    ],
)
def test_dedicated_key_is_never_a_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    _write_nanobot(tmp_path, {"bf16": {"apiKey": "bf16-nano-key"}})
    _write_openclaw(tmp_path, {"BF16_API_KEY": "bf16-claw-key"})
    monkeypatch.setenv("BF16_API_KEY", "sk-bf16-v1-test")

    resolved, kwargs = build_llm_kwargs(model)

    assert resolved == (model or resolver._DEFAULT_MODEL)
    assert kwargs == {}


def test_nanobot_selection_without_a_local_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_nanobot(tmp_path, {"openrouter": {"apiKey": "or-key"}}, model=MODEL)
    with pytest.raises(ValueError, match="BF16_API_KEY"):
        build_llm_kwargs("")

    monkeypatch.setenv("BF16_API_KEY", "sk-bf16-v1-test")
    assert build_llm_kwargs("") == (
        "openai/deepseek/deepseek-v4.1-flash-uncensored",
        {"api_key": "sk-bf16-v1-test", "api_base": BF16_BASE},
    )


def test_openclaw_key_and_nanobot_fallback(tmp_path: Path) -> None:
    _write_nanobot(tmp_path, {"openrouter": {"apiKey": "or-key"}})
    _write_openclaw(
        tmp_path,
        {
            "OPENROUTER_API_KEY": "or-key",
            "BF16_API_KEY": "bf16-claw-key",
            "OPENSPACE_LLM_API_KEY": "generic-key",
            "BF16_API_BASE": "https://example.org",
        },
    )

    _, kwargs = build_llm_kwargs(MODEL)

    assert kwargs == {"api_key": "bf16-claw-key", "api_base": BF16_BASE}


def test_existing_providers_are_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("TRUSTEDROUTER_API_KEY", "tr-key")
    monkeypatch.setenv("BF16_API_KEY", "sk-bf16-v1-test")
    _write_nanobot(
        tmp_path,
        {"bf16": {"apiKey": "bf16-nano-key"}, "trustedrouter": {"apiKey": "tr-nano"}},
        provider="bf16",
    )

    or_model = "openrouter/anthropic/claude-sonnet-4.5"
    assert build_llm_kwargs(or_model) == (or_model, {"api_key": "or-key"})

    tr_model = "trustedrouter/anthropic/claude-sonnet-5.5"
    assert build_llm_kwargs(tr_model) == (
        "openai/anthropic/claude-sonnet-5.5",
        {"api_key": "tr-key", "api_base": "https://api.trustedrouter.com/v1"},
    )


def test_bf16_key_not_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="openspace.host_detection")
    secret = "sk-bf16-v1-secret-value"
    monkeypatch.setenv("BF16_API_KEY", secret)

    build_llm_kwargs(MODEL)

    assert secret not in caplog.text


@pytest.mark.parametrize(
    ("model", "expected_input", "expected_cached", "expected_output"),
    [
        ("deepseek/deepseek-v4.1-flash-uncensored", 0.0765, 0.03, 0.342),
        ("deepseek/deepseek-v4.1-flash-uncensored-fast", 0.108, 0.05, 0.405),
        ("moonshotai/kimi-k3.1-pro-uncensored", 1.95, 0.28, 6.9),
        ("qwen/qwen4-35b-a3b-uncensored", 0.058, 0.02, 0.34),
        ("zai-org/glm-5.3-flash-uncensored", 0.3, 0.065, 1.12),
        ("zai-org/glm-5.3-uncensored", 1.35, 0.25, 4.2),
        ("zai-org/glm-5.4-uncensored", 2.0, 0.28, 4.4),
    ],
)
def test_bf16_cost_lookup_matches_live_catalog(
    model: str,
    expected_input: float,
    expected_cached: float,
    expected_output: float,
) -> None:
    assert canonical_model_name(f"bf16/{model}") == model
    assert canonical_model_name(f"openai/{model}") == model

    costs, unknown = get_model_costs(f"openai/{model}")
    assert unknown is False
    assert costs.input_tokens == pytest.approx(expected_input)
    assert costs.prompt_cache_read_tokens == pytest.approx(expected_cached)
    assert costs.prompt_cache_write_tokens == pytest.approx(expected_input)
    assert costs.output_tokens == pytest.approx(expected_output)
    assert costs.web_search_requests == 0.0

    usage = TokenUsage(
        input_tokens=1_000_000,
        cache_read_input_tokens=400_000,
        output_tokens=500_000,
    )
    usd, cost_unknown = get_model_cost_with_unknown(f"openai/{model}", usage)
    expected_usd = (
        0.6 * expected_input + 0.4 * expected_cached + 0.5 * expected_output
    )
    assert cost_unknown is False
    assert usd == pytest.approx(expected_usd)


def test_bf16_smart_router_cost_uses_provider_cost_when_present() -> None:
    assert canonical_model_name("bf16/auto") == "bf16/auto"
    assert canonical_model_name("bf16/bf16/auto:coding") == "bf16/auto:coding"
    assert canonical_model_name("openai/bf16/auto:reasoning") == "bf16/auto:reasoning"

    _, unknown_without_provider_cost = get_model_costs("openai/bf16/auto")
    assert unknown_without_provider_cost is True

    usd, unknown_with_provider_cost = get_model_cost_with_unknown(
        "openai/bf16/auto",
        TokenUsage(input_tokens=1000, output_tokens=500, cost=0.00123),
    )
    assert unknown_with_provider_cost is False
    assert usd == pytest.approx(0.00123)


@pytest.mark.parametrize(
    "bf16_model",
    [
        "bf16/deepseek/deepseek-v4.1-flash-uncensored",
        "bf16/deepseek/deepseek-v4.1-flash-uncensored-fast",
        "bf16/qwen/qwen4-35b-a3b-uncensored",
        "bf16/zai-org/glm-5.3-flash-uncensored",
        "bf16/zai-org/glm-5.3-uncensored",
        "bf16/zai-org/glm-5.4-uncensored",
        "bf16/moonshotai/kimi-k3.1-pro-uncensored",
        "bf16/auto",
        "bf16/auto:reasoning",
    ],
)
def test_bf16_thinking_and_effort_use_openai_compatible_params(
    monkeypatch: pytest.MonkeyPatch, bf16_model: str
) -> None:
    from litellm.utils import get_optional_params

    monkeypatch.setenv("BF16_API_KEY", "sk-bf16-v1-test")
    resolved, _ = build_llm_kwargs(bf16_model)

    assert supports_thinking(resolved) is True
    assert supports_thinking_with_tools(resolved) is True
    assert model_supports_effort(resolved) is True
    assert get_model_max_output_tokens(resolved) == 131_072

    params, budget = build_thinking_request_params(
        ThinkingConfig.enabled(4096), resolved, effort="high", max_output_tokens=8192
    )
    effort_params = build_effort_request_params(
        get_effort_config(resolved, "high"), resolved
    )
    assert params == effort_params == {
        "reasoning_effort": "high",
        "allowed_openai_params": ["reasoning_effort"],
    }
    assert budget == 0

    bare = resolved.removeprefix("openai/")
    sent = get_optional_params(model=bare, custom_llm_provider="openai", **params)
    assert sent["reasoning_effort"] == "high"

    # Untouched default disabled thinking leaves the request unchanged.
    assert build_thinking_request_params(
        ThinkingConfig.disabled(source="disabled"),
        resolved,
        max_output_tokens=8192,
    ) == ({}, 0)


@pytest.mark.parametrize(
    ("bf16_model", "expected_effort"),
    [
        ("bf16/deepseek/deepseek-v4.1-flash-uncensored", "none"),
        ("bf16/deepseek/deepseek-v4.1-flash-uncensored-fast", "none"),
        ("bf16/qwen/qwen4-35b-a3b-uncensored", "none"),
        ("bf16/zai-org/glm-5.3-flash-uncensored", "low"),
        ("bf16/zai-org/glm-5.3-uncensored", "low"),
        ("bf16/zai-org/glm-5.4-uncensored", "low"),
        ("bf16/moonshotai/kimi-k3.1-pro-uncensored", "low"),
    ],
)
@pytest.mark.parametrize("off_value", ["none", "off"])
def test_bf16_reasoning_off_semantics(
    monkeypatch: pytest.MonkeyPatch,
    bf16_model: str,
    expected_effort: str,
    off_value: str,
) -> None:
    from litellm.utils import get_optional_params

    monkeypatch.setenv("BF16_API_KEY", "sk-bf16-v1-test")
    resolved, _ = build_llm_kwargs(bf16_model)

    for config in (
        ThinkingConfig.enabled(4096),
        ThinkingConfig.disabled(source="explicit"),
        ThinkingConfig.disabled(source="compact"),
    ):
        params, budget = build_thinking_request_params(
            config, resolved, effort=off_value, max_output_tokens=8192
        )
        assert params == {
            "reasoning_effort": expected_effort,
            "allowed_openai_params": ["reasoning_effort"],
        }
        assert budget == 0

        bare = resolved.removeprefix("openai/")
        sent = get_optional_params(model=bare, custom_llm_provider="openai", **params)
        assert sent["reasoning_effort"] == expected_effort

    # Explicit/compact disabled thinking without an effort string also maps accurately.
    compact_params, compact_budget = build_thinking_request_params(
        ThinkingConfig.disabled(source="compact"),
        resolved,
        max_output_tokens=8192,
    )
    assert compact_params == {
        "reasoning_effort": expected_effort,
        "allowed_openai_params": ["reasoning_effort"],
    }
    assert compact_budget == 0


def test_bf16_respects_disable_thinking_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BF16_API_KEY", "sk-bf16-v1-test")
    monkeypatch.setenv("OPENSPACE_DISABLE_THINKING", "1")
    resolved, _ = build_llm_kwargs(MODEL)

    assert supports_thinking(resolved) is False
    assert build_thinking_request_params(
        ThinkingConfig.enabled(4096), resolved, effort="high", max_output_tokens=8192
    ) == ({}, 0)


def test_chat_key_does_not_enable_skill_embeddings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openspace.skill_engine.skill_ranker import SkillRanker

    monkeypatch.setenv("BF16_API_KEY", "sk-bf16-v1-test")
    urlopen = Mock()
    monkeypatch.setattr("urllib.request.urlopen", urlopen)

    # BF16.ai does not host /v1/embeddings; BF16_API_KEY must never trigger
    # embedding requests.
    assert embedding.resolve_embedding_api() == (None, "https://api.openai.com/v1")
    assert embedding.generate_embedding("private skill") is None
    assert SkillRanker._generate_embedding("private skill") is None
    urlopen.assert_not_called()

    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    assert embedding.resolve_embedding_api() == (
        "or-key",
        "https://openrouter.ai/api/v1",
    )
