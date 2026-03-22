# Browser Agent Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a conversational movie-finding agent that uses real browser automation (Playwright) to find showtimes, rank results, and assist with booking up to the payment step.

**Architecture:** React chat UI streams SSE events from a FastAPI backend. The backend runs an OpenAI GPT-4o tool-use loop that drives a Playwright browser. Sessions are in-memory with a 30-minute TTL.

**Tech Stack:** Python 3.11+, FastAPI, OpenAI SDK, Playwright + playwright-stealth, pytest, Vite + React + TypeScript

---

## Chunk 1: Project Scaffold + Config + Session Store

### Task 1: Create directory structure and configuration files

**Files:**
- Create: `backend/__init__.py`
- Create: `backend/tools/__init__.py`
- Create: `backend/tests/__init__.py`
- Create: `backend/config.py`
- Create: `requirements.txt`
- Create: `.env.example`

- [ ] **Step 1: Create directory structure**

```bash
mkdir -p backend/tools backend/tests frontend
touch backend/__init__.py backend/tools/__init__.py backend/tests/__init__.py
```

Expected: directories created, no errors.

- [ ] **Step 2: Create `requirements.txt`**

```
fastapi==0.111.0
uvicorn[standard]==0.29.0
openai==1.30.0
playwright==1.44.0
playwright-stealth==1.0.6
python-dotenv==1.0.1
pytest==8.2.0
pytest-asyncio==0.23.6
httpx==0.27.0
```

- [ ] **Step 3: Create `.env.example`**

```
OPENAI_API_KEY=sk-...
PLAYWRIGHT_BROWSER=chromium
SESSION_TTL_SECONDS=1800
AGENT_MAX_ITERATIONS=15
EXTRACT_MAX_CHARS=8000
NAVIGATION_TIMEOUT_MS=10000
```

- [ ] **Step 4: Create `backend/config.py`**

```python
import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY: str = os.environ["OPENAI_API_KEY"]
PLAYWRIGHT_BROWSER: str = os.getenv("PLAYWRIGHT_BROWSER", "chromium")
SESSION_TTL_SECONDS: int = int(os.getenv("SESSION_TTL_SECONDS", "1800"))
AGENT_MAX_ITERATIONS: int = int(os.getenv("AGENT_MAX_ITERATIONS", "15"))
EXTRACT_MAX_CHARS: int = int(os.getenv("EXTRACT_MAX_CHARS", "8000"))
NAVIGATION_TIMEOUT_MS: int = int(os.getenv("NAVIGATION_TIMEOUT_MS", "10000"))
```

- [ ] **Step 5: Write test for config**

`backend/tests/test_config.py`:

```python
import os
import pytest


def test_config_defaults(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("SESSION_TTL_SECONDS", raising=False)
    monkeypatch.delenv("AGENT_MAX_ITERATIONS", raising=False)
    monkeypatch.delenv("EXTRACT_MAX_CHARS", raising=False)
    monkeypatch.delenv("NAVIGATION_TIMEOUT_MS", raising=False)
    import importlib
    import backend.config as cfg
    importlib.reload(cfg)
    assert cfg.SESSION_TTL_SECONDS == 1800
    assert cfg.AGENT_MAX_ITERATIONS == 15
    assert cfg.EXTRACT_MAX_CHARS == 8000
    assert cfg.NAVIGATION_TIMEOUT_MS == 10000


def test_config_missing_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    import importlib
    import backend.config as cfg
    with pytest.raises(KeyError):
        importlib.reload(cfg)
```

- [ ] **Step 6: Install dependencies and run config test**

Run from the repo root (`/home/hitarthpatel/Desktop/movie_agent`):

```bash
pip install -r requirements.txt
playwright install chromium
python -m pytest backend/tests/test_config.py -v
```

Expected: 2 tests pass.

- [ ] **Step 7: Commit**

```bash
git add requirements.txt .env.example backend/
git commit -m "feat: project scaffold with config module"
```

---

### Task 2: Session store

**Files:**
- Create: `backend/session.py`
- Create: `backend/tests/test_session.py`

- [ ] **Step 1: Write the failing tests**

`backend/tests/test_session.py`:

```python
import time
import pytest
import importlib


@pytest.fixture(autouse=True)
def reset_sessions():
    """Clear in-memory store between tests."""
    import backend.session as s
    s._sessions.clear()
    yield
    s._sessions.clear()


def test_get_or_create_new_session():
    import backend.session as s
    session, is_new = s.get_or_create(None)
    assert is_new is True
    assert session.session_id is not None
    assert session.messages == []
    assert session.page is None
    assert session.locked is False


def test_get_or_create_existing_session():
    import backend.session as s
    session1, _ = s.get_or_create(None)
    session2, is_new = s.get_or_create(session1.session_id)
    assert is_new is False
    assert session2.session_id == session1.session_id


def test_get_or_create_unknown_id_creates_new():
    import backend.session as s
    session, is_new = s.get_or_create("nonexistent-id")
    assert is_new is True
    assert session.session_id == "nonexistent-id"


def test_lock_and_unlock():
    import backend.session as s
    session, _ = s.get_or_create(None)
    sid = session.session_id
    assert s.lock(sid) is True
    assert s.lock(sid) is False  # already locked
    s.unlock(sid)
    assert s.lock(sid) is True  # can lock again after unlock


def test_touch_updates_last_active():
    import backend.session as s
    session, _ = s.get_or_create(None)
    sid = session.session_id
    original = session.last_active
    time.sleep(0.01)
    s.touch(sid)
    assert s.get(sid).last_active > original


def test_expired_ids():
    import backend.session as s
    session, _ = s.get_or_create(None)
    sid = session.session_id
    # Force last_active to be old
    s._sessions[sid].last_active = time.time() - 3600
    expired = s.expired_ids(ttl_seconds=1800)
    assert sid in expired


def test_remove():
    import backend.session as s
    session, _ = s.get_or_create(None)
    sid = session.session_id
    removed = s.remove(sid)
    assert removed.session_id == sid
    assert s.get(sid) is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run from repo root:

```bash
python -m pytest backend/tests/test_session.py -v
```

Expected: ImportError or ModuleNotFoundError — `session` not yet created.

- [ ] **Step 3: Implement `backend/session.py`**

```python
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Session:
    session_id: str
    messages: list = field(default_factory=list)
    page: object = None  # playwright Page — typed as object to avoid import cycle
    last_active: float = field(default_factory=time.time)
    locked: bool = False


_sessions: dict[str, Session] = {}


def get_or_create(session_id: Optional[str]) -> tuple[Session, bool]:
    """Return (session, is_new). Creates a new session if id is None or unknown."""
    if session_id and session_id in _sessions:
        return _sessions[session_id], False
    new_id = session_id or str(uuid.uuid4())
    session = Session(session_id=new_id)
    _sessions[new_id] = session
    return session, True


def get(session_id: str) -> Optional[Session]:
    return _sessions.get(session_id)


def touch(session_id: str) -> None:
    if session_id in _sessions:
        _sessions[session_id].last_active = time.time()


def lock(session_id: str) -> bool:
    """Acquire lock. Returns True if acquired, False if already locked."""
    session = _sessions.get(session_id)
    if not session or session.locked:
        return False
    session.locked = True
    return True


def unlock(session_id: str) -> None:
    session = _sessions.get(session_id)
    if session:
        session.locked = False


def expired_ids(ttl_seconds: int) -> list[str]:
    cutoff = time.time() - ttl_seconds
    return [sid for sid, s in _sessions.items() if s.last_active < cutoff]


def remove(session_id: str) -> Optional[Session]:
    return _sessions.pop(session_id, None)


def all_sessions() -> dict[str, Session]:
    return _sessions
```

- [ ] **Step 4: Run tests to verify they pass**

Run from repo root:

```bash
python -m pytest backend/tests/test_session.py -v
```

Expected: 7 tests pass.

- [ ] **Step 5: Commit**

```bash
git add backend/session.py backend/tests/test_session.py
git commit -m "feat: in-memory session store with TTL and locking"
```

---

## Chunk 2: Browser Tools

### Task 3: Playwright browser lifecycle (`browser.py`)

**Files:**
- Create: `backend/tools/browser.py`
- Create: `backend/tests/test_browser.py`

- [ ] **Step 1: Write the failing tests**

`backend/tests/test_browser.py`:

```python
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.mark.asyncio
async def test_new_page_applies_stealth():
    """new_page() should call stealth_async on the created page."""
    mock_page = AsyncMock()
    mock_context = AsyncMock()
    mock_context.new_page = AsyncMock(return_value=mock_page)
    mock_browser = MagicMock()
    mock_browser.is_connected.return_value = True
    mock_browser.new_context = AsyncMock(return_value=mock_context)

    with patch("backend.tools.browser._browser", mock_browser), \
         patch("backend.tools.browser.stealth_async", new_callable=AsyncMock) as mock_stealth:
        from backend.tools.browser import new_page
        page = await new_page()

    mock_stealth.assert_awaited_once_with(mock_page)
    assert page is mock_page


@pytest.mark.asyncio
async def test_close_page_closes_context():
    """close_page() should close both page and its context."""
    mock_context = AsyncMock()
    mock_page = AsyncMock()
    mock_page.context = mock_context

    from backend.tools.browser import close_page
    await close_page(mock_page)

    mock_page.close.assert_awaited_once()
    mock_context.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_close_page_swallows_errors():
    """close_page() should not raise if the context.close() call fails."""
    mock_context = AsyncMock()
    mock_context.close.side_effect = Exception("context already closed")
    mock_page = AsyncMock()
    mock_page.context = mock_context
    # page.close() succeeds but context.close() raises — both are inside the try/except

    from backend.tools.browser import close_page
    await close_page(mock_page)  # Should not raise
```

- [ ] **Step 2: Run tests to verify they fail**

Run from repo root:

```bash
python -m pytest backend/tests/test_browser.py -v
```

Expected: ImportError — `tools.browser` not yet created.

- [ ] **Step 3: Implement `backend/tools/browser.py`**

```python
from playwright.async_api import async_playwright, Browser, Page
from playwright_stealth import stealth_async
import backend.config as config

_browser: Browser | None = None


async def get_browser() -> Browser:
    global _browser
    if _browser is None or not _browser.is_connected():
        pw = await async_playwright().start()
        browser_type = getattr(pw, config.PLAYWRIGHT_BROWSER)
        _browser = await browser_type.launch(headless=True)
    return _browser


async def new_page() -> Page:
    browser = await get_browser()
    context = await browser.new_context(
        user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    )
    page = await context.new_page()
    await stealth_async(page)
    return page


async def close_page(page: Page) -> None:
    try:
        context = page.context
        await page.close()
        await context.close()
    except Exception:
        pass


async def close_browser() -> None:
    global _browser
    if _browser:
        await _browser.close()
        _browser = None
```

- [ ] **Step 4: Run tests to verify they pass**

Run from repo root:

```bash
python -m pytest backend/tests/test_browser.py -v
```

Expected: 3 tests pass.

- [ ] **Step 5: Commit**

```bash
git add backend/tools/browser.py backend/tests/test_browser.py
git commit -m "feat: Playwright browser lifecycle with stealth"
```

---

### Task 4: Browser actions + OpenAI tool definitions (`actions.py`)

> **Tool naming note:** The spec table uses `type` but the implementation uses `type_text` throughout to avoid shadowing Python's builtin `type`. The OpenAI tool definition, `_execute_tool` dispatch, and all tests use `type_text` consistently.

**Files:**
- Create: `backend/tools/actions.py`
- Create: `backend/tests/test_actions.py`

- [ ] **Step 1: Write the failing tests**

`backend/tests/test_actions.py`:

```python
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.fixture
def mock_page():
    page = AsyncMock()
    page.url = "https://google.com"
    page.title = AsyncMock(return_value="Google")
    return page


@pytest.mark.asyncio
async def test_navigate_allowed_domain(mock_page):
    mock_page.goto = AsyncMock(return_value=MagicMock())
    mock_page.title = AsyncMock(return_value="Google Search")
    mock_page.url = "https://www.google.com/search?q=test"

    from backend.tools.actions import navigate
    result = await navigate(mock_page, "https://www.google.com/search?q=movies")

    assert "Google Search" in result
    mock_page.goto.assert_awaited_once()


@pytest.mark.asyncio
async def test_navigate_blocked_domain(mock_page):
    from backend.tools.actions import navigate
    result = await navigate(mock_page, "https://evil.com/phishing")

    assert "not in the allowed list" in result
    mock_page.goto.assert_not_awaited()


@pytest.mark.asyncio
async def test_navigate_subdomain_allowed(mock_page):
    """www.google.com should resolve to google.com and be allowed."""
    mock_page.goto = AsyncMock(return_value=MagicMock())
    mock_page.title = AsyncMock(return_value="Google")
    mock_page.url = "https://www.google.com"

    from backend.tools.actions import navigate
    result = await navigate(mock_page, "https://www.google.com")
    assert "Error" not in result


@pytest.mark.asyncio
async def test_click_success(mock_page):
    mock_page.click = AsyncMock()

    from backend.tools.actions import click
    result = await click(mock_page, "button:has-text('Buy')")

    assert "Clicked" in result
    mock_page.click.assert_awaited_once_with("button:has-text('Buy')", timeout=5000)


@pytest.mark.asyncio
async def test_click_failure(mock_page):
    mock_page.click = AsyncMock(side_effect=Exception("element not found"))

    from backend.tools.actions import click
    result = await click(mock_page, "#missing")

    assert "Click error" in result


@pytest.mark.asyncio
async def test_type_text_success(mock_page):
    mock_page.fill = AsyncMock()
    mock_page.type = AsyncMock()

    from backend.tools.actions import type_text
    result = await type_text(mock_page, "input[name='search']", "Dune")

    assert "Typed" in result
    mock_page.fill.assert_awaited_once_with("input[name='search']", "")
    mock_page.type.assert_awaited_once_with("input[name='search']", "Dune", delay=50)


@pytest.mark.asyncio
async def test_extract_content_truncates(mock_page):
    long_text = "x" * 20000
    mock_page.evaluate = AsyncMock(return_value=long_text)
    mock_page.title = AsyncMock(return_value="Test Page")
    mock_page.url = "https://google.com"

    with patch("backend.tools.actions.config") as mock_cfg:
        mock_cfg.EXTRACT_MAX_CHARS = 8000
        from backend.tools import actions
        result = await actions.extract_content(mock_page)

    assert len(result["text"]) == 8000
    assert result["url"] == "https://google.com"
    assert result["title"] == "Test Page"


@pytest.mark.asyncio
async def test_screenshot_returns_base64(mock_page):
    mock_page.screenshot = AsyncMock(return_value=b"fakepng")

    from backend.tools.actions import screenshot
    result = await screenshot(mock_page)

    import base64
    assert result == base64.b64encode(b"fakepng").decode("utf-8")


def test_tool_definitions_structure():
    from backend.tools.actions import TOOL_DEFINITIONS
    names = {t["function"]["name"] for t in TOOL_DEFINITIONS}
    assert names == {"navigate", "click", "type_text", "extract_content", "screenshot"}
    for tool in TOOL_DEFINITIONS:
        assert "description" in tool["function"]
        assert "parameters" in tool["function"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run from repo root:

```bash
python -m pytest backend/tests/test_actions.py -v
```

Expected: ImportError — `tools.actions` not yet created.

- [ ] **Step 3: Implement `backend/tools/actions.py`**

```python
import base64
from urllib.parse import urlparse

from playwright.async_api import Page

import backend.config as config

ALLOWED_DOMAINS = {
    "google.com",
    "bookmyshow.com",
    "fandango.com",
    "imdb.com",
    "rottentomatoes.com",
}


def _root_domain(url: str) -> str:
    """Extract root domain: 'www.google.com' → 'google.com'."""
    host = urlparse(url).netloc.lower().removeprefix("www.")
    parts = host.split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else host


async def navigate(page: Page, url: str) -> str:
    domain = _root_domain(url)
    if domain not in ALLOWED_DOMAINS:
        return f"Error: domain '{domain}' is not in the allowed list: {sorted(ALLOWED_DOMAINS)}"
    try:
        await page.goto(url, timeout=config.NAVIGATION_TIMEOUT_MS, wait_until="domcontentloaded")
        title = await page.title()
        return f"Navigated to: {title} ({page.url})"
    except Exception as e:
        return f"Navigation error: {e}"


async def click(page: Page, selector: str) -> str:
    try:
        await page.click(selector, timeout=5000)
        return f"Clicked: {selector}"
    except Exception as e:
        return f"Click error: {e}"


async def type_text(page: Page, selector: str, text: str) -> str:
    try:
        await page.fill(selector, "")
        await page.type(selector, text, delay=50)
        return f"Typed into {selector}"
    except Exception as e:
        return f"Type error: {e}"


async def extract_content(page: Page) -> dict:
    try:
        text = await page.evaluate(
            """() => {
                const clone = document.cloneNode(true);
                clone.querySelectorAll('script, style, noscript').forEach(el => el.remove());
                return clone.body?.innerText || document.body.innerText || '';
            }"""
        )
        return {
            "text": text[: config.EXTRACT_MAX_CHARS],
            "url": page.url,
            "title": await page.title(),
        }
    except Exception as e:
        return {"text": f"Extract error: {e}", "url": page.url, "title": ""}


async def screenshot(page: Page) -> str:
    try:
        png = await page.screenshot(type="png")
        return base64.b64encode(png).decode("utf-8")
    except Exception as e:
        return f"Screenshot error: {e}"


# OpenAI tool definitions
TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "navigate",
            "description": (
                "Navigate to a URL. Only allowed domains: google.com, bookmyshow.com, "
                "fandango.com, imdb.com, rottentomatoes.com. Returns page title and URL."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full URL to navigate to"}
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "click",
            "description": (
                "Click a DOM element using a CSS selector. "
                "Prefer Playwright text selectors like button:has-text('Buy Tickets')."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "selector": {
                        "type": "string",
                        "description": "CSS selector for the element to click",
                    }
                },
                "required": ["selector"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "type_text",
            "description": "Clear an input field and type text into it.",
            "parameters": {
                "type": "object",
                "properties": {
                    "selector": {
                        "type": "string",
                        "description": "CSS selector for the input field",
                    },
                    "text": {"type": "string", "description": "Text to type"},
                },
                "required": ["selector", "text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "extract_content",
            "description": (
                "Extract visible text from the current page. "
                "Returns {text, url, title}. Text is truncated to EXTRACT_MAX_CHARS."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "screenshot",
            "description": (
                "Take a screenshot of the current page for visual inspection. "
                "Use when elements are hard to find by selector or page layout is unclear."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]
```

- [ ] **Step 4: Run tests to verify they pass**

Run from repo root:

```bash
python -m pytest backend/tests/test_actions.py -v
```

Expected: 9 tests pass.

- [ ] **Step 5: Commit**

```bash
git add backend/tools/actions.py backend/tests/test_actions.py
git commit -m "feat: browser action tools with OpenAI tool definitions"
```

---

## Chunk 3: Agent Loop

### Task 5: OpenAI tool-use agent loop (`agent.py`)

**Files:**
- Create: `backend/agent.py`
- Create: `backend/tests/test_agent.py`

- [ ] **Step 1: Write the failing tests**

`backend/tests/test_agent.py`:

```python
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.fixture
def mock_page():
    return AsyncMock()


def _make_response(content=None, tool_calls=None, finish_reason=None):
    """Build a mock OpenAI response object."""
    choice = MagicMock()
    choice.finish_reason = finish_reason or ("stop" if content else "tool_calls")
    choice.message.content = content
    choice.message.tool_calls = tool_calls or []
    choice.message.model_dump = MagicMock(return_value={
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {"id": tc.id, "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
            for tc in (tool_calls or [])
        ],
    })
    response = MagicMock()
    response.choices = [choice]
    return response


def _make_tool_call(call_id, fn_name, args_dict):
    tc = MagicMock()
    tc.id = call_id
    tc.function.name = fn_name
    tc.function.arguments = json.dumps(args_dict)
    return tc


@pytest.mark.asyncio
async def test_agent_returns_answer_on_stop(mock_page):
    """Agent should yield an answer event when OpenAI returns stop."""
    final_response = _make_response(content="Here are the movies!", finish_reason="stop")

    with patch("backend.agent.client") as mock_client:
        mock_client.chat.completions.create = AsyncMock(return_value=final_response)
        from backend.agent import run_agent
        messages = [{"role": "user", "content": "Find movies in Mumbai"}]
        events = [e async for e in run_agent(messages, mock_page)]

    assert any(e["type"] == "answer" for e in events)
    answer = next(e for e in events if e["type"] == "answer")
    assert answer["text"] == "Here are the movies!"


@pytest.mark.asyncio
async def test_agent_emits_step_events_for_tool_calls(mock_page):
    """Agent should emit a step event for each tool call."""
    tool_call = _make_tool_call("call_1", "navigate", {"url": "https://google.com"})
    tool_response = _make_response(tool_calls=[tool_call], finish_reason="tool_calls")
    final_response = _make_response(content="Done!", finish_reason="stop")

    with patch("backend.agent.client") as mock_client, \
         patch("backend.agent._execute_tool", new_callable=AsyncMock) as mock_exec:
        mock_client.chat.completions.create = AsyncMock(
            side_effect=[tool_response, final_response]
        )
        mock_exec.return_value = "Navigated to: Google (https://google.com)"
        from backend.agent import run_agent
        messages = [{"role": "user", "content": "Find movies"}]
        events = [e async for e in run_agent(messages, mock_page)]

    step_events = [e for e in events if e["type"] == "step"]
    assert len(step_events) == 1
    assert step_events[0]["tool"] == "navigate"


@pytest.mark.asyncio
async def test_agent_stops_at_max_iterations(mock_page):
    """Agent should call LLM for a summary and stop after max_iterations."""
    tool_call = _make_tool_call("call_x", "navigate", {"url": "https://google.com"})
    tool_response = _make_response(tool_calls=[tool_call], finish_reason="tool_calls")
    summary_response = _make_response(content="Here is what I found: nothing yet.", finish_reason="stop")

    call_count = 0

    async def side_effect(**kwargs):
        nonlocal call_count
        call_count += 1
        # First 2 calls return tool_calls, 3rd (summary) returns stop
        if call_count <= 2:
            return tool_response
        return summary_response

    with patch("backend.agent.client") as mock_client, \
         patch("backend.agent._execute_tool", new_callable=AsyncMock) as mock_exec:
        mock_client.chat.completions.create = AsyncMock(side_effect=side_effect)
        mock_exec.return_value = "ok"
        from backend.agent import run_agent
        messages = [{"role": "user", "content": "loop forever"}]
        events = [e async for e in run_agent(messages, mock_page, max_iterations=2)]

    answer_events = [e for e in events if e["type"] == "answer"]
    assert len(answer_events) == 1
    assert "found" in answer_events[0]["text"].lower()


@pytest.mark.asyncio
async def test_agent_injects_screenshot_as_vision(mock_page):
    """When screenshot tool is called, next OpenAI call should include image_url content."""
    screenshot_b64 = "abc123base64"
    screenshot_call = _make_tool_call("call_ss", "screenshot", {})
    tool_response = _make_response(tool_calls=[screenshot_call], finish_reason="tool_calls")
    final_response = _make_response(content="I can see the page.", finish_reason="stop")

    captured_calls = []

    async def capture_create(**kwargs):
        captured_calls.append(kwargs["messages"])
        if len(captured_calls) == 1:
            return tool_response
        return final_response

    with patch("backend.agent.client") as mock_client, \
         patch("backend.agent._execute_tool", new_callable=AsyncMock) as mock_exec:
        mock_client.chat.completions.create = AsyncMock(side_effect=capture_create)
        mock_exec.return_value = screenshot_b64
        from backend.agent import run_agent
        messages = [{"role": "user", "content": "What do you see?"}]
        events = [e async for e in run_agent(messages, mock_page)]

    # The second OpenAI call should include image_url content
    second_call_messages = captured_calls[1]
    image_messages = [
        m for m in second_call_messages
        if isinstance(m.get("content"), list)
        and any(c.get("type") == "image_url" for c in m["content"])
    ]
    assert len(image_messages) == 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run from repo root:

```bash
python -m pytest backend/tests/test_agent.py -v
```

Expected: ImportError — `agent` not yet created.

- [ ] **Step 3: Implement `backend/agent.py`**

```python
import json
from typing import AsyncGenerator

from openai import AsyncOpenAI
from playwright.async_api import Page

import backend.config as config
from backend.tools.actions import (
    navigate, click, type_text, extract_content, screenshot, TOOL_DEFINITIONS
)

client = AsyncOpenAI(api_key=config.OPENAI_API_KEY)

SYSTEM_PROMPT = """You are a movie-finding assistant. Help users find movies, showtimes, and book tickets.

## Site Selection
- India (cities like Mumbai, Delhi, Bangalore, Chennai) → bookmyshow.com
- US (cities like New York, LA, Chicago, Seattle) → fandango.com
- Unknown / global → google.com (search: "[movie name] showtimes [city]")
- Movie details, ratings → imdb.com or rottentomatoes.com

NEVER navigate to any domain not in this list: google.com, bookmyshow.com, fandango.com, imdb.com, rottentomatoes.com.

## Ranking Results
Rank movies by: IMDb/Google rating (descending) → earliest showtime after current time → price (if shown).
Present the top 3 options with: title, theater, showtime, rating, and booking URL.

## Booking Assist
Help select seats and fill ticket count. STOP when you detect a payment page:
- Page contains card number or CVV input fields
- URL contains /payment, /checkout, or /pay
Then return: "Ready — complete your booking here: [current URL]"

## CSS Selectors
Prefer Playwright text-based selectors: button:has-text("Buy Tickets"), a:has-text("Show Details").
If a selector fails, call screenshot() to see the page visually, then retry.

## Errors
If a tool returns an error or a site is blocked, try an alternate allowed site. Inform the user if all fail.

Be concise. Present findings directly without narrating every step."""


async def run_agent(
    messages: list,
    page: Page,
    max_iterations: int = config.AGENT_MAX_ITERATIONS,
) -> AsyncGenerator[dict, None]:
    """
    Run the ReAct tool-use loop. Yields SSE event dicts: step, answer.
    Modifies `messages` in-place so session memory persists across turns.
    """
    pending_screenshot_b64: str | None = None
    iterations = 0

    while iterations < max_iterations:
        iterations += 1

        call_messages = list(messages)
        if pending_screenshot_b64:
            call_messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": "Screenshot of current page:"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{pending_screenshot_b64}"},
                    },
                ],
            })
            pending_screenshot_b64 = None

        response = await client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + call_messages,
            tools=TOOL_DEFINITIONS,
            tool_choice="auto",
        )
        choice = response.choices[0]

        if choice.finish_reason == "stop":
            text = choice.message.content or ""
            messages.append({"role": "assistant", "content": text})
            yield {"type": "answer", "text": text}
            return

        tool_calls = choice.message.tool_calls or []
        messages.append(choice.message.model_dump(exclude_none=True))

        for tool_call in tool_calls:
            fn_name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)

            result = await _execute_tool(fn_name, args, page)

            if fn_name == "screenshot" and not str(result).startswith("Screenshot error"):
                pending_screenshot_b64 = result
                tool_result_text = "Screenshot taken — analyzing visually."
            else:
                tool_result_text = result if isinstance(result, str) else json.dumps(result)

            yield {"type": "step", "tool": fn_name, "summary": _summarize(fn_name, args, tool_result_text)}

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": tool_result_text,
            })

    # Max iterations reached — ask the LLM to summarize findings from the conversation so far
    summary_response = await client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            *messages,
            {"role": "user", "content": "You've reached your action limit. Summarize what you found so far in a helpful way. If you found no results, say so clearly."},
        ],
    )
    summary_text = summary_response.choices[0].message.content or "Action limit reached with no results found."
    messages.append({"role": "assistant", "content": summary_text})
    yield {"type": "answer", "text": summary_text}


async def _execute_tool(fn_name: str, args: dict, page: Page) -> str | dict:
    if fn_name == "navigate":
        return await navigate(page, args["url"])
    elif fn_name == "click":
        return await click(page, args["selector"])
    elif fn_name == "type_text":
        return await type_text(page, args["selector"], args["text"])
    elif fn_name == "extract_content":
        return await extract_content(page)
    elif fn_name == "screenshot":
        return await screenshot(page)
    else:
        return f"Unknown tool: {fn_name}"


def _summarize(fn_name: str, args: dict, result: str | dict) -> str:
    if fn_name == "navigate":
        return result if isinstance(result, str) else str(result)
    elif fn_name == "click":
        return f"Clicked '{args.get('selector')}'"
    elif fn_name == "type_text":
        return f"Typed into '{args.get('selector')}'"
    elif fn_name == "extract_content":
        # result is a dict {text, url, title} — use text length for the summary
        text_len = len(result.get("text", "")) if isinstance(result, dict) else len(result)
        return f"Extracted page content ({text_len} chars)"
    elif fn_name == "screenshot":
        return "Took a screenshot for visual analysis"
    return f"Called {fn_name}"
```

- [ ] **Step 4: Run tests to verify they pass**

Run from repo root:

```bash
python -m pytest backend/tests/test_agent.py -v
```

Expected: 4 tests pass.

- [ ] **Step 5: Commit**

```bash
git add backend/agent.py backend/tests/test_agent.py
git commit -m "feat: OpenAI GPT-4o tool-use agent loop with vision support"
```

---

## Chunk 4: FastAPI Endpoint

### Task 6: FastAPI app with SSE `/chat` endpoint (`main.py`)

> **Dependency:** Chunks 1–3 must be complete before this task. `main.py` imports `close_page` from `backend.tools.browser` (Task 3) and `run_agent` from `backend.agent` (Task 5).

**Files:**
- Create: `backend/main.py`
- Create: `backend/tests/test_main.py`

- [ ] **Step 1: Write the failing tests**

`backend/tests/test_main.py`:

```python
import json
import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from httpx import AsyncClient, ASGITransport


@pytest.fixture(autouse=True)
def reset_sessions():
    import backend.session as s
    s._sessions.clear()
    yield
    s._sessions.clear()


@pytest.fixture
def app():
    from backend.main import app
    return app


@pytest.mark.asyncio
async def test_chat_new_session_emits_session_event(app):
    """POST /chat without session_id should emit a session event first."""
    async def fake_agent(messages, page, **kwargs):
        yield {"type": "answer", "text": "Hello!"}

    mock_page = AsyncMock()
    mock_page.is_closed.return_value = False

    with patch("backend.main.run_agent", fake_agent), \
         patch("backend.main.new_page", AsyncMock(return_value=mock_page)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/chat", json={"message": "hi"})

    assert response.status_code == 200
    lines = [l for l in response.text.split("\n") if l.startswith("data:")]
    events = [json.loads(l[6:]) for l in lines]
    types = [e["type"] for e in events]
    assert "session" in types
    assert types[0] == "session"
    assert "session_id" in events[0]


@pytest.mark.asyncio
async def test_chat_existing_session_no_session_event(app):
    """POST /chat with known session_id should NOT emit a session event."""
    import backend.session as s
    existing, _ = s.get_or_create(None)
    existing.page = AsyncMock()
    existing.page.is_closed.return_value = False

    async def fake_agent(messages, page, **kwargs):
        yield {"type": "answer", "text": "Hi again!"}

    with patch("backend.main.run_agent", fake_agent):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post(
                "/chat", json={"session_id": existing.session_id, "message": "hi"}
            )

    lines = [l for l in response.text.split("\n") if l.startswith("data:")]
    events = [json.loads(l[6:]) for l in lines]
    assert not any(e["type"] == "session" for e in events)


@pytest.mark.asyncio
async def test_chat_locked_session_returns_409(app):
    """POST /chat to a locked session should return 409."""
    import backend.session as s
    existing, _ = s.get_or_create(None)
    s.lock(existing.session_id)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/chat", json={"session_id": existing.session_id, "message": "hi"}
        )

    assert response.status_code == 409


@pytest.mark.asyncio
async def test_chat_stream_includes_done_event(app):
    """SSE stream should always end with a done event."""
    async def fake_agent(messages, page, **kwargs):
        yield {"type": "answer", "text": "Result"}

    mock_page = AsyncMock()
    mock_page.is_closed.return_value = False

    with patch("backend.main.run_agent", fake_agent), \
         patch("backend.main.new_page", AsyncMock(return_value=mock_page)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/chat", json={"message": "find movies"})

    lines = [l for l in response.text.split("\n") if l.startswith("data:")]
    events = [json.loads(l[6:]) for l in lines]
    assert events[-1]["type"] == "done"


@pytest.mark.asyncio
async def test_chat_agent_error_emits_error_then_done(app):
    """If the agent raises, an error event and then done should be emitted."""
    async def failing_agent(messages, page, **kwargs):
        raise RuntimeError("boom")
        yield  # make it a generator

    mock_page = AsyncMock()
    mock_page.is_closed.return_value = False

    with patch("backend.main.run_agent", failing_agent), \
         patch("backend.main.new_page", AsyncMock(return_value=mock_page)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/chat", json={"message": "boom"})

    lines = [l for l in response.text.split("\n") if l.startswith("data:")]
    events = [json.loads(l[6:]) for l in lines]
    types = [e["type"] for e in events]
    assert "error" in types
    assert types[-1] == "done"
```

- [ ] **Step 2: Run tests to verify they fail**

Run from repo root:

```bash
python -m pytest backend/tests/test_main.py -v
```

Expected: ImportError — `main` not yet created.

- [ ] **Step 3: Implement `backend/main.py`**

```python
import asyncio
import json
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

import backend.config as config
import backend.session as session_store
from backend.agent import run_agent
from backend.tools.browser import new_page, close_page


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(_cleanup_loop())
    yield
    task.cancel()


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["POST"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    message: str


@app.post("/chat")
async def chat(req: ChatRequest):
    session, is_new = session_store.get_or_create(req.session_id)

    if not session_store.lock(session.session_id):
        raise HTTPException(
            status_code=409,
            detail="Session is busy. Please wait for the current request to finish.",
        )

    async def event_stream():
        try:
            if is_new:
                yield f"data: {json.dumps({'type': 'session', 'session_id': session.session_id})}\n\n"

            if session.page is None or session.page.is_closed():
                session.page = await new_page()

            session.messages.append({"role": "user", "content": req.message})
            session_store.touch(session.session_id)

            async for event in run_agent(session.messages, session.page):
                yield f"data: {json.dumps(event)}\n\n"

            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        finally:
            session_store.unlock(session.session_id)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


async def _cleanup_loop():
    """Remove expired sessions every 60 seconds."""
    while True:
        await asyncio.sleep(60)
        for sid in session_store.expired_ids(config.SESSION_TTL_SECONDS):
            s = session_store.remove(sid)
            if s and s.page:
                await close_page(s.page)
```

- [ ] **Step 4: Run tests to verify they pass**

Run from repo root:

```bash
python -m pytest backend/tests/test_main.py -v
```

Expected: 5 tests pass.

- [ ] **Step 5: Run full backend test suite**

Run from repo root:

```bash
python -m pytest backend/tests/ -v
```

Expected: All tests pass.

- [ ] **Step 6: Commit**

```bash
git add backend/main.py backend/tests/test_main.py
git commit -m "feat: FastAPI SSE /chat endpoint with session management and cleanup"
```

---

## Chunk 5: React Frontend

### Task 7: Scaffold Vite project + shared types

**Files:**
- Create: `frontend/` (Vite scaffold)
- Create: `frontend/src/types.ts`

- [ ] **Step 1: Scaffold Vite + React + TypeScript project**

Run from repo root (`/home/hitarthpatel/Desktop/movie_agent`):

```bash
npm create vite@latest frontend -- --template react-ts
cd frontend && npm install
```

Expected: `frontend/` created with `src/App.tsx`, `src/main.tsx`, etc.

- [ ] **Step 2: Remove boilerplate files**

Delete the default boilerplate to start clean:

```bash
rm frontend/src/App.css frontend/src/assets/react.svg public/vite.svg
```

- [ ] **Step 3: Create `frontend/src/types.ts`**

```typescript
export type SSEEvent =
  | { type: 'session'; session_id: string }
  | { type: 'step'; tool: string; summary: string }
  | { type: 'answer'; text: string }
  | { type: 'error'; message: string }
  | { type: 'done' };

export interface Step {
  tool: string;
  summary: string;
}

export interface Message {
  role: 'user' | 'agent';
  text: string;
  steps: Step[];
  isStreaming: boolean;
}
```

- [ ] **Step 4: Commit**

```bash
git add frontend/
git commit -m "feat: scaffold Vite React TypeScript frontend"
```

---

### Task 8: SSE hook (`useSSE.ts`)

**Files:**
- Create: `frontend/src/hooks/useSSE.ts`

- [ ] **Step 1: Create `frontend/src/hooks/useSSE.ts`**

```typescript
import { useState, useRef, useCallback } from 'react';
import type { SSEEvent, Message, Step } from '../types';

const API_URL = 'http://localhost:8000';

export function useSSE() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const sessionIdRef = useRef<string | null>(null);

  const sendMessage = useCallback(async (text: string) => {
    // Append user message
    setMessages(prev => [
      ...prev,
      { role: 'user', text, steps: [], isStreaming: false },
    ]);

    // Placeholder for agent response
    setMessages(prev => [
      ...prev,
      { role: 'agent', text: '', steps: [], isStreaming: true },
    ]);
    setIsStreaming(true);

    try {
      const response = await fetch(`${API_URL}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: sessionIdRef.current,
          message: text,
        }),
      });

      if (!response.ok || !response.body) {
        throw new Error(`HTTP ${response.status}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() ?? '';

        for (const line of lines) {
          if (!line.startsWith('data: ')) continue;
          const raw = line.slice(6).trim();
          if (!raw) continue;

          const event: SSEEvent = JSON.parse(raw);
          handleEvent(event);
        }
      }
    } catch (err) {
      setMessages(prev => {
        const updated = [...prev];
        const last = { ...updated[updated.length - 1] };
        last.text = `Connection error: ${err}`;
        last.isStreaming = false;
        updated[updated.length - 1] = last;
        return updated;
      });
      setIsStreaming(false);
    }
  }, []);

  function handleEvent(event: SSEEvent) {
    if (event.type === 'session') {
      sessionIdRef.current = event.session_id;
    } else if (event.type === 'step') {
      const step: Step = { tool: event.tool, summary: event.summary };
      setMessages(prev => {
        const updated = [...prev];
        const last = { ...updated[updated.length - 1] };
        last.steps = [...last.steps, step];
        updated[updated.length - 1] = last;
        return updated;
      });
    } else if (event.type === 'answer') {
      setMessages(prev => {
        const updated = [...prev];
        const last = { ...updated[updated.length - 1] };
        last.text = event.text;
        updated[updated.length - 1] = last;
        return updated;
      });
    } else if (event.type === 'error') {
      setMessages(prev => {
        const updated = [...prev];
        const last = { ...updated[updated.length - 1] };
        last.text = `Error: ${event.message}`;
        updated[updated.length - 1] = last;
        return updated;
      });
    } else if (event.type === 'done') {
      setMessages(prev => {
        const updated = [...prev];
        const last = { ...updated[updated.length - 1] };
        last.isStreaming = false;
        updated[updated.length - 1] = last;
        return updated;
      });
      setIsStreaming(false);
    }
  }

  return { messages, isStreaming, sendMessage };
}
```

- [ ] **Step 2: Verify TypeScript compiles**

```bash
cd frontend && npx tsc --noEmit
```

Expected: No errors.

- [ ] **Step 3: Commit**

```bash
git add frontend/src/hooks/ frontend/src/types.ts
git commit -m "feat: useSSE hook for fetch-based SSE streaming"
```

---

### Task 9: UI components and wiring

**Files:**
- Create: `frontend/src/components/MessageBubble.tsx`
- Create: `frontend/src/components/ChatWindow.tsx`
- Modify: `frontend/src/App.tsx`
- Create: `frontend/src/index.css` (minimal styles)

- [ ] **Step 1: Create `frontend/src/components/MessageBubble.tsx`**

```tsx
import { useState } from 'react';
import type { Message } from '../types';

interface Props {
  message: Message;
}

export function MessageBubble({ message }: Props) {
  const [stepsOpen, setStepsOpen] = useState(false);

  return (
    <div className={`bubble ${message.role}`}>
      {message.isStreaming && !message.text && (
        <span className="thinking">Thinking…</span>
      )}
      {message.text && <p>{message.text}</p>}
      {message.steps.length > 0 && (
        <details
          open={stepsOpen}
          onToggle={e => setStepsOpen((e.target as HTMLDetailsElement).open)}
        >
          <summary>
            {message.steps.length} step{message.steps.length > 1 ? 's' : ''} taken
          </summary>
          <ol>
            {message.steps.map((s, i) => (
              <li key={i}>
                <strong>{s.tool}:</strong> {s.summary}
              </li>
            ))}
          </ol>
        </details>
      )}
    </div>
  );
}
```

- [ ] **Step 2: Create `frontend/src/components/ChatWindow.tsx`**

```tsx
import { useRef, useEffect, useState } from 'react';
import type { Message } from '../types';
import { MessageBubble } from './MessageBubble';

interface Props {
  messages: Message[];
  isStreaming: boolean;
  onSend: (text: string) => void;
}

export function ChatWindow({ messages, isStreaming, onSend }: Props) {
  const [input, setInput] = useState('');
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const text = input.trim();
    if (!text || isStreaming) return;
    setInput('');
    onSend(text);
  };

  return (
    <div className="chat-window">
      <div className="messages">
        {messages.length === 0 && (
          <p className="empty-state">Ask me about movies — showtimes, ratings, bookings.</p>
        )}
        {messages.map((m, i) => (
          <MessageBubble key={i} message={m} />
        ))}
        <div ref={bottomRef} />
      </div>
      <form onSubmit={handleSubmit} className="input-bar">
        <input
          value={input}
          onChange={e => setInput(e.target.value)}
          placeholder="e.g. Sci-fi movies tonight in Mumbai"
          disabled={isStreaming}
          autoFocus
        />
        <button type="submit" disabled={isStreaming || !input.trim()}>
          Send
        </button>
      </form>
    </div>
  );
}
```

- [ ] **Step 3: Replace `frontend/src/App.tsx`**

```tsx
import { useSSE } from './hooks/useSSE';
import { ChatWindow } from './components/ChatWindow';
import './index.css';

export default function App() {
  const { messages, isStreaming, sendMessage } = useSSE();

  return (
    <div className="app">
      <header className="app-header">
        <h1>Movie Agent</h1>
        <span className="subtitle">Powered by GPT-4o + Playwright</span>
      </header>
      <ChatWindow messages={messages} isStreaming={isStreaming} onSend={sendMessage} />
    </div>
  );
}
```

- [ ] **Step 4: Create `frontend/src/index.css`**

```css
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

body {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  background: #0f0f0f;
  color: #e8e8e8;
  height: 100vh;
  display: flex;
  flex-direction: column;
}

.app {
  display: flex;
  flex-direction: column;
  height: 100vh;
}

.app-header {
  padding: 16px 24px;
  border-bottom: 1px solid #2a2a2a;
  display: flex;
  align-items: baseline;
  gap: 12px;
}

.app-header h1 { font-size: 1.25rem; }
.app-header .subtitle { font-size: 0.8rem; color: #666; }

.chat-window {
  display: flex;
  flex-direction: column;
  flex: 1;
  overflow: hidden;
}

.messages {
  flex: 1;
  overflow-y: auto;
  padding: 24px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.empty-state { color: #555; text-align: center; margin-top: 40px; }

.bubble {
  max-width: 75%;
  padding: 12px 16px;
  border-radius: 12px;
  line-height: 1.5;
}

.bubble.user {
  background: #1a6cf5;
  align-self: flex-end;
  border-bottom-right-radius: 4px;
}

.bubble.agent {
  background: #1e1e1e;
  border: 1px solid #2a2a2a;
  align-self: flex-start;
  border-bottom-left-radius: 4px;
}

.thinking { color: #888; font-style: italic; }

details { margin-top: 8px; font-size: 0.85rem; color: #aaa; }
details summary { cursor: pointer; }
details ol { margin: 6px 0 0 16px; }
details li { margin: 2px 0; }

.input-bar {
  display: flex;
  padding: 16px 24px;
  gap: 8px;
  border-top: 1px solid #2a2a2a;
}

.input-bar input {
  flex: 1;
  padding: 10px 14px;
  background: #1e1e1e;
  border: 1px solid #333;
  border-radius: 8px;
  color: #e8e8e8;
  font-size: 1rem;
}

.input-bar input:disabled { opacity: 0.5; }

.input-bar button {
  padding: 10px 20px;
  background: #1a6cf5;
  color: white;
  border: none;
  border-radius: 8px;
  font-size: 1rem;
  cursor: pointer;
}

.input-bar button:disabled { opacity: 0.4; cursor: not-allowed; }
```

- [ ] **Step 5: Verify TypeScript compiles with no errors**

```bash
cd frontend && npx tsc --noEmit
```

Expected: No errors.

- [ ] **Step 6: Start dev servers and do a smoke test**

Terminal 1 (backend — must be running first; CORS is configured for `localhost:5173`):
```bash
OPENAI_API_KEY=your-key uvicorn backend.main:app --reload --port 8000
```

Terminal 2 (frontend):
```bash
cd frontend && npm run dev
```

Open `http://localhost:5173`. Type "hi" into the chat — you should see the message appear and a streamed response. If you see a network error in the UI, confirm the backend is running on port 8000. If you see a CORS error in the browser console, confirm `allow_origins` in `main.py` includes `http://localhost:5173`.

- [ ] **Step 7: Commit**

```bash
git add frontend/src/
git commit -m "feat: React chat UI with SSE streaming, step display, and dark theme"
```

---

## Final Verification

- [ ] **Run full backend test suite**

Run from repo root:

```bash
python -m pytest backend/tests/ -v
```

Expected: All tests pass.

- [ ] **Verify frontend builds for production**

```bash
cd frontend && npm run build
```

Expected: `dist/` created, no TypeScript or build errors.

- [ ] **Final commit**

```bash
git add .
git commit -m "feat: complete Phase 1 browser agent — movies domain"
```
