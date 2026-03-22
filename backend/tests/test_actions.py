import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.mark.asyncio
async def test_web_search_returns_results():
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "data": {
            "webPages": {
                "value": [
                    {"name": "Dune 2", "url": "https://example.com/dune2", "summary": "Dune Part Two info"},
                    {"name": "Dune Review", "url": "https://example.com/review", "summary": "Great movie"},
                ]
            }
        }
    }
    mock_response.raise_for_status = MagicMock()

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    with patch("backend.tools.actions.httpx.AsyncClient", return_value=mock_client):
        from backend.tools.actions import web_search
        results = await web_search("Dune 2 movie")

    assert len(results) == 2
    assert results[0]["title"] == "Dune 2"
    assert results[0]["url"] == "https://example.com/dune2"
    assert results[0]["snippet"] == "Dune Part Two info"


@pytest.mark.asyncio
async def test_web_search_handles_error():
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(side_effect=Exception("network error"))
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    with patch("backend.tools.actions.httpx.AsyncClient", return_value=mock_client):
        from backend.tools.actions import web_search
        results = await web_search("test query")

    assert len(results) == 1
    assert "error" in results[0]


@pytest.mark.asyncio
async def test_get_page_content_success():
    html = "<html><head><title>Test Page</title></head><body><p>Hello world</p></body></html>"
    mock_response = MagicMock()
    mock_response.text = html
    mock_response.url = "https://example.com/page"
    mock_response.raise_for_status = MagicMock()

    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    with patch("backend.tools.actions.httpx.AsyncClient", return_value=mock_client):
        from backend.tools.actions import get_page_content
        result = await get_page_content("https://example.com/page")

    assert "Hello world" in result["text"]
    assert result["title"] == "Test Page"


@pytest.mark.asyncio
async def test_get_page_content_truncates():
    long_text = "x " * 10000
    html = f"<html><head><title>Big</title></head><body><p>{long_text}</p></body></html>"
    mock_response = MagicMock()
    mock_response.text = html
    mock_response.url = "https://example.com"
    mock_response.raise_for_status = MagicMock()

    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    with patch("backend.tools.actions.httpx.AsyncClient", return_value=mock_client), \
         patch("backend.tools.actions.config") as mock_cfg:
        mock_cfg.EXTRACT_MAX_CHARS = 8000
        from backend.tools.actions import get_page_content
        result = await get_page_content("https://example.com")

    assert len(result["text"]) <= 8000


@pytest.mark.asyncio
async def test_get_page_content_handles_error():
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(side_effect=Exception("connection refused"))
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    with patch("backend.tools.actions.httpx.AsyncClient", return_value=mock_client):
        from backend.tools.actions import get_page_content
        result = await get_page_content("https://example.com/bad")

    assert "Fetch error" in result["text"]


def test_tool_definitions_structure():
    from backend.tools.actions import TOOL_DEFINITIONS
    names = {t["function"]["name"] for t in TOOL_DEFINITIONS}
    assert names == {"web_search", "get_page_content"}
    for tool in TOOL_DEFINITIONS:
        assert "description" in tool["function"]
        assert "parameters" in tool["function"]
