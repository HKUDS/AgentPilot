"""Unit tests for the opt-in WebRouter web search provider (no network, no package)."""

from __future__ import annotations

import asyncio
import sys
import traceback
from types import SimpleNamespace
from typing import Any

import pytest

from openspace.config.grounding import WebSearchConfig
from openspace.grounding.backends.web.session import _build_search_providers
from openspace.tools.web_search_tool import (
    SEARCH_SNIPPET_MAX_CHARS,
    SEARCH_TIMEOUT_SECONDS,
    WebRouterSearchProvider,
    WebSearchProvider,
    WebSearchProviderError,
    WebSearchTool,
    _provider_from_name,
    get_default_provider_names,
    run_web_search,
)


class FakeProviderError(Exception):
    def __init__(self, message: str, **facts: Any) -> None:
        super().__init__(message)
        self.__dict__.update(facts)


def _item(url: str, title: str = "Title", description: str = "Text") -> Any:
    return SimpleNamespace(url=url, title=title, description=description)


@pytest.fixture
def fake_router(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Stand in for the ``web_router`` module and record how it is used."""
    state = SimpleNamespace(
        results=[], error=None, hang=False, init=[], calls=[], closed=0, cancelled=0
    )

    class FakeRouter:
        def __init__(self, **kwargs: Any) -> None:
            state.init.append(kwargs)

        async def __aenter__(self) -> "FakeRouter":
            return self

        async def __aexit__(self, *exc: Any) -> None:
            state.closed += 1

        async def search(self, query: str, **kwargs: Any) -> Any:
            state.calls.append((query, kwargs))
            if state.error:
                raise state.error
            if state.hang:
                try:
                    await asyncio.sleep(60)
                except asyncio.CancelledError:
                    state.cancelled += 1
                    raise
            return SimpleNamespace(results=state.results)

    monkeypatch.setitem(
        sys.modules, "web_router", SimpleNamespace(AsyncWebRouter=FakeRouter)
    )
    monkeypatch.delenv("OPENSPACE_WEBROUTER_USE_KEYS", raising=False)
    return state


def test_default_provider_order_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "OPENSPACE_WEB_SEARCH_PROVIDER",
        "ANTHROPIC_API_KEY",
        "TAVILY_API_KEY",
        "BRAVE_SEARCH_API_KEY",
        "SERPAPI_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENSPACE_WEBROUTER_USE_KEYS", "true")
    assert get_default_provider_names() == ("duckduckgo",)
    assert [p.name for p in _build_search_providers(WebSearchConfig())] == [
        "duckduckgo"
    ]


def test_both_registries_build_the_provider_by_name() -> None:
    provider = _provider_from_name("WebRouter", max_results=5)
    assert isinstance(provider, WebRouterSearchProvider)
    assert provider.max_results == 5

    config = WebSearchConfig(provider_order=["webrouter"], max_searches_per_call=6)
    (session_provider,) = _build_search_providers(config)
    assert isinstance(session_provider, WebRouterSearchProvider)
    assert session_provider.max_results == 6


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, False), ("", False), ("false", False), ("0", False), ("true", True)],
)
def test_environment_keys_are_used_only_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
    fake_router: SimpleNamespace,
    value: str | None,
    expected: bool,
) -> None:
    if value is not None:
        monkeypatch.setenv("OPENSPACE_WEBROUTER_USE_KEYS", value)
    asyncio.run(WebRouterSearchProvider().search(query="q"))
    assert fake_router.init == [{"use_environment": expected}]


def test_search_maps_request_and_results(fake_router: SimpleNamespace) -> None:
    fake_router.results = [
        _item("https://docs.python.org/3/", "Python docs", "Reference"),
        _item("https://python.org/long", "", "A" * (SEARCH_SNIPPET_MAX_CHARS + 50)),
        _item("https://python.org/empty", "No snippet", ""),
        _item("https://other.example/page"),
        _item("javascript:alert(1)"),
        _item("https://python.org/over-the-limit"),
    ]
    provider = WebRouterSearchProvider(max_results=3)
    response = asyncio.run(
        provider.search(query="python", allowed_domains=["*.Python.org"])
    )

    ((query, options),) = fake_router.calls
    assert query == "python"
    assert options == {
        "max_results": 3,
        "include_domains": ["python.org"],
        "exclude_domains": None,
        "timeout": SEARCH_TIMEOUT_SECONDS,
        "data_apis": False,
    }
    assert response.provider == "webrouter"
    (block,) = response.results
    assert not isinstance(block, str)
    first, second, third = block.content
    assert (first.title, first.url, first.snippet) == (
        "Python docs",
        "https://docs.python.org/3/",
        "Reference",
    )
    assert second.title == "https://python.org/long"
    assert second.snippet is not None
    assert len(second.snippet) == SEARCH_SNIPPET_MAX_CHARS
    assert third.snippet is None
    assert fake_router.closed == 1


def test_blocked_domains_are_sent_and_applied_locally(
    fake_router: SimpleNamespace,
) -> None:
    fake_router.results = [
        _item("https://sub.spam.example/bad"),
        _item("https://example.org/ok"),
    ]
    response = asyncio.run(
        WebRouterSearchProvider().search(query="q", blocked_domains=["spam.example"])
    )
    assert fake_router.calls[0][1]["exclude_domains"] == ["spam.example"]
    (block,) = response.results
    assert not isinstance(block, str)
    assert [hit.url for hit in block.content] == ["https://example.org/ok"]


def test_errors_name_the_failure_without_repeating_provider_text(
    fake_router: SimpleNamespace,
) -> None:
    secret = "dummy-secret-key"
    refused = FakeProviderError(f"bad key {secret}", kind="auth", status_code=401)
    broken = ValueError(f"illegal header {secret}")
    fake_router.error = FakeProviderError(
        f"all failed: {secret}", failures={"one": refused, "two": broken}
    )
    with pytest.raises(WebSearchProviderError) as caught:
        asyncio.run(WebRouterSearchProvider(use_environment=True).search(query="q"))
    assert str(caught.value) == (
        "WebRouter search failed: one: auth (HTTP 401); two: ValueError"
    )
    assert secret not in "".join(traceback.format_exception(caught.value))
    assert fake_router.closed == 1

    fake_router.error = ValueError(secret)
    with pytest.raises(WebSearchProviderError, match="router: ValueError$"):
        asyncio.run(WebRouterSearchProvider().search(query="q"))


def test_missing_package_falls_through_to_the_next_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "web_router", None)
    with pytest.raises(WebSearchProviderError, match=r"openspace\[webrouter\]"):
        asyncio.run(WebRouterSearchProvider().search(query="q"))

    class NextProvider(WebSearchProvider):
        name = "next"

        async def search(self, **kwargs: Any) -> Any:
            return SimpleNamespace(results=(), provider=self.name)

    output = asyncio.run(
        run_web_search("q", providers=[WebRouterSearchProvider(), NextProvider()])
    )
    assert output.provider == "next"


def test_abort_cancels_the_running_search(fake_router: SimpleNamespace) -> None:
    fake_router.hang = True

    async def abort_soon() -> None:
        event = asyncio.Event()
        asyncio.get_running_loop().call_later(0.01, event.set)
        await WebRouterSearchProvider().search(query="q", abort_event=event)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(abort_soon())
    assert fake_router.cancelled == 1
    assert fake_router.closed == 1


def test_tool_end_to_end(fake_router: SimpleNamespace) -> None:
    fake_router.results = [_item("https://example.com/one", "Result one")]
    tool = WebSearchTool(providers=[WebRouterSearchProvider()])
    result = asyncio.run(tool._arun(query="example query"))
    assert result.status.value == "success"
    assert "https://example.com/one" in result.content
    assert result.metadata["provider"] == "webrouter"
