import logging

import httpx
from bs4 import BeautifulSoup

import backend.config as config

logger = logging.getLogger(__name__)

_HTTP_TIMEOUT = 15  # seconds
_LANGSEARCH_URL = "https://api.langsearch.com/v1/web-search"


async def web_search(query: str, max_results: int = 8) -> list[dict]:
    """Search the web using LangSearch API and return results."""
    try:
        async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT) as client:
            resp = await client.post(
                _LANGSEARCH_URL,
                headers={
                    "Authorization": f"Bearer {config.LANGSEARCH_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "query": query,
                    "freshness": "noLimit",
                    "summary": True,
                    "count": max_results,
                },
            )
            resp.raise_for_status()
            data = resp.json()

        results = data.get("data", {}).get("webPages", {}).get("value", [])
        return [
            {
                "title": r.get("name", ""),
                "url": r.get("url", ""),
                "snippet": r.get("summary", "") or r.get("snippet", ""),
            }
            for r in results
        ]
    except Exception as e:
        logger.warning("Web search error: %s", e)
        return [{"error": f"Search failed: {e}"}]


async def get_page_content(url: str) -> dict:
    """Fetch a URL and extract its visible text content."""
    try:
        async with httpx.AsyncClient(
            timeout=_HTTP_TIMEOUT,
            follow_redirects=True,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/125.0.0.0 Safari/537.36"
                )
            },
        ) as client:
            resp = await client.get(url)
            resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "html.parser")
        # Remove non-visible elements
        for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
            tag.decompose()

        text = soup.get_text(separator=" ", strip=True)
        return {
            "text": text[: config.EXTRACT_MAX_CHARS],
            "url": str(resp.url),
            "title": soup.title.string.strip() if soup.title and soup.title.string else "",
        }
    except Exception as e:
        logger.warning("Page fetch error for %s: %s", url, e)
        return {"text": f"Fetch error: {e}", "url": url, "title": ""}


# OpenAI tool definitions
TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web using LangSearch. Returns a list of results with title, url, and snippet/summary. "
                "Use this to find flights, prices, schedules, airline info, and any other live travel information."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query"},
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results to return (default 8)",
                        "default": 8,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_page_content",
            "description": (
                "Fetch a URL and extract its visible text content. "
                "Use this to get detailed information from a specific webpage found via web_search. "
                "Returns {text, url, title}. Text is truncated to a max length."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full URL to fetch and extract content from"}
                },
                "required": ["url"],
            },
        },
    },
]
