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
    async def fake_agent(messages, **kwargs):
        yield {"type": "answer", "text": "Hello!"}

    with patch("backend.main.run_agent", fake_agent):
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

    async def fake_agent(messages, **kwargs):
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
    async def fake_agent(messages, **kwargs):
        yield {"type": "answer", "text": "Result"}

    with patch("backend.main.run_agent", fake_agent):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/chat", json={"message": "find movies"})

    lines = [l for l in response.text.split("\n") if l.startswith("data:")]
    events = [json.loads(l[6:]) for l in lines]
    assert events[-1]["type"] == "done"


@pytest.mark.asyncio
async def test_chat_agent_error_emits_error_then_done(app):
    """If the agent raises, an error event and then done should be emitted."""
    async def failing_agent(messages, **kwargs):
        raise RuntimeError("boom")
        yield  # make it a generator

    with patch("backend.main.run_agent", failing_agent):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/chat", json={"message": "boom"})

    lines = [l for l in response.text.split("\n") if l.startswith("data:")]
    events = [json.loads(l[6:]) for l in lines]
    types = [e["type"] for e in events]
    assert "error" in types
    assert types[-1] == "done"
