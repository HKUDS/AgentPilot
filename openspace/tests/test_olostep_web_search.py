"""Unit tests for the opt-in Olostep web search provider."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from openspace.config.grounding import WebSearchConfig
from openspace.grounding.backends.web.session import _build_search_providers
from openspace.tools import web_search_tool
from openspace.tools.web_search_tool import (
    DEFAULT_OLOSTEP_SEARCH_URL,
    OLOSTEP_MAX_RESULTS,
    SEARCH_SNIPPET_MAX_CHARS,
    OlostepSearchProvider,
    SearchResult,
    WebSearchProviderError,
    WebSearchTool,
    _provider_from_name,
    get_default_provider_names,
)


def _stub_post_json(monkeypatch: pytest.MonkeyPatch, response: Any) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    async def fake_post_json(url: str, payload: Any, **kwargs: Any) -> Any:
        captured.update(url=url, payload=dict(payload), **kwargs)
        return response

    monkeypatch.setattr(web_search_tool, "_post_json", fake_post_json)
    return captured


def _links(*links: Any) -> dict[str, Any]:
    return {"object": "search", "result": {"links": list(links)}}


def test_key_alone_does_not_enable_olostep(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "OPENSPACE_WEB_SEARCH_PROVIDER",
        "ANTHROPIC_API_KEY",
        "TAVILY_API_KEY",
        "BRAVE_SEARCH_API_KEY",
        "SERPAPI_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OLOSTEP_API_KEY", "test-key")
    assert get_default_provider_names() == ("duckduckgo",)


def test_explicit_selection_builds_olostep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLOSTEP_API_KEY", " test-key\n")
    monkeypatch.setenv("OPENSPACE_WEB_SEARCH_PROVIDER", "olostep,duckduckgo")
    assert get_default_provider_names() == ("olostep", "duckduckgo")
    assert isinstance(_provider_from_name("olostep"), OlostepSearchProvider)

    providers = _build_search_providers(
        WebSearchConfig(provider_order=["olostep"], max_searches_per_call=6)
    )
    assert len(providers) == 1
    provider = providers[0]
    assert isinstance(provider, OlostepSearchProvider)
    assert provider.api_key == "test-key"
    assert provider.max_results == 6


@pytest.mark.parametrize(
    ("key", "message"),
    [("", "is not set"), ("bad\nkey", "is malformed"), ("kéy", "is malformed")],
)
def test_unusable_key_is_refused_without_echoing_it(
    monkeypatch: pytest.MonkeyPatch, key: str, message: str
) -> None:
    captured = _stub_post_json(monkeypatch, _links())
    with pytest.raises(WebSearchProviderError, match=f"^OLOSTEP_API_KEY {message}$"):
        asyncio.run(OlostepSearchProvider(api_key=key).search(query="test"))
    assert captured == {}


def test_search_sends_request_and_parses_links(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENSPACE_OLOSTEP_SEARCH_URL", raising=False)
    captured = _stub_post_json(
        monkeypatch,
        _links(
            {
                "url": "https://docs.example.com/a",
                "title": "A",
                "description": " First. ",
            },
            {
                "url": "https://docs.example.com/b",
                "title": None,
                "description": "x" * 5000,
            },
            {"url": "https://docs.example.com/c", "title": "C", "description": None},
            {"url": "https://other.test/d", "title": "Outside the allowed domain"},
            {"url": "javascript:alert(1)", "title": "Not a web page"},
            {"title": "No URL"},
            "not an object",
        ),
    )
    response = asyncio.run(
        OlostepSearchProvider(api_key="test-key", max_results=5).search(
            query="example", allowed_domains=["*.example.com", " "]
        )
    )

    assert captured == {
        "url": DEFAULT_OLOSTEP_SEARCH_URL,
        "payload": {"query": "example", "limit": 5, "include_domains": ["example.com"]},
        "headers": {"Authorization": "Bearer test-key"},
        "abort_event": None,
        "allow_redirects": False,
        "redact": "test-key",
    }
    assert response.provider == "olostep"
    block = response.results[0]
    assert isinstance(block, SearchResult)
    first, second, third = block.content
    assert (first.title, first.url, first.snippet) == (
        "A",
        "https://docs.example.com/a",
        "First.",
    )
    assert second.title == "https://docs.example.com/b"
    assert (
        second.snippet is not None and len(second.snippet) == SEARCH_SNIPPET_MAX_CHARS
    )
    assert third.snippet is None


def test_blocked_domains_custom_endpoint_and_result_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENSPACE_OLOSTEP_SEARCH_URL", "https://proxy.example/search")
    captured = _stub_post_json(
        monkeypatch,
        _links(
            {"url": "https://ok.example/1", "title": "Keep"},
            {"url": "https://sub.spam.example/2", "title": "Drop"},
        ),
    )
    response = asyncio.run(
        OlostepSearchProvider(api_key="test-key", max_results=100).search(
            query="example", blocked_domains=["spam.example"]
        )
    )
    assert captured["url"] == "https://proxy.example/search"
    assert captured["payload"] == {
        "query": "example",
        "limit": OLOSTEP_MAX_RESULTS,
        "exclude_domains": ["spam.example"],
    }
    block = response.results[0]
    assert isinstance(block, SearchResult)
    assert [hit.url for hit in block.content] == ["https://ok.example/1"]


@pytest.mark.parametrize(
    "response", [[], {}, {"result": None}, {"result": {"links": None}}]
)
def test_malformed_response_is_an_error(
    monkeypatch: pytest.MonkeyPatch, response: Any
) -> None:
    _stub_post_json(monkeypatch, response)
    with pytest.raises(WebSearchProviderError, match="returned no results list"):
        asyncio.run(OlostepSearchProvider(api_key="test-key").search(query="test"))


def test_empty_results_are_not_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_post_json(monkeypatch, _links())
    response = asyncio.run(
        OlostepSearchProvider(api_key="test-key").search(query="test")
    )
    assert response.results == (
        SearchResult(tool_use_id="web_search_olostep", content=()),
    )


def test_web_search_tool_returns_olostep_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_post_json(
        monkeypatch, _links({"url": "https://example.com/one", "title": "One"})
    )
    tool = WebSearchTool(providers=[OlostepSearchProvider(api_key="test-key")])
    result = asyncio.run(tool._arun(query="example query"))
    assert result.status.value == "success"
    assert "https://example.com/one" in result.content
    assert result.metadata["provider"] == "olostep"
