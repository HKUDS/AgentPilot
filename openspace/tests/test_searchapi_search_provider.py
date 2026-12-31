"""Unit tests for the fields the SearchApi web search provider passes on."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from openspace.tools import web_search_tool
from openspace.tools.web_search_tool import SearchApiSearchProvider, SearchHit

IMAGE = "data:image/png;base64,iVBORw0KGgo="


def test_searchapi_search_leaves_inline_images_out(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_get_json(url: str, **kwargs: Any) -> dict[str, Any]:
        return {
            "search_metadata": {"status": "Success"},
            "knowledge_graph": {"title": "Cake", "image": IMAGE},
            "organic_results": [
                {
                    "title": "Chocolate cake",
                    "link": "https://example.com/cake",
                    "domain": "example.com",
                    "snippet": "A simple recipe.",
                    "favicon": IMAGE,
                    "thumbnail": IMAGE,
                    "images": [{"image": IMAGE}],
                }
            ],
        }

    monkeypatch.setattr(web_search_tool, "_get_json", fake_get_json)
    provider = SearchApiSearchProvider(api_key="sa-test-key", max_results=5)

    response = asyncio.run(provider.search(query="chocolate cake"))

    assert "data:image" not in repr(response)
    assert response.results[0].content == (
        SearchHit(
            title="Chocolate cake",
            url="https://example.com/cake",
            snippet="A simple recipe.",
        ),
    )
