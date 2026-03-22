import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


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
async def test_agent_returns_answer_on_stop():
    """Agent should yield an answer event when OpenAI returns stop."""
    final_response = _make_response(content="Here are the movies!", finish_reason="stop")

    with patch("backend.agent.client") as mock_client:
        mock_client.chat.completions.create = AsyncMock(return_value=final_response)
        from backend.agent import run_agent
        messages = [{"role": "user", "content": "Find movies in Mumbai"}]
        events = [e async for e in run_agent(messages)]

    assert any(e["type"] == "answer" for e in events)
    answer = next(e for e in events if e["type"] == "answer")
    assert answer["text"] == "Here are the movies!"


@pytest.mark.asyncio
async def test_agent_emits_step_events_for_tool_calls():
    """Agent should emit a step event for each tool call."""
    tool_call = _make_tool_call("call_1", "web_search", {"query": "movies in Mumbai"})
    tool_response = _make_response(tool_calls=[tool_call], finish_reason="tool_calls")
    final_response = _make_response(content="Done!", finish_reason="stop")

    with patch("backend.agent.client") as mock_client, \
         patch("backend.agent._execute_tool", new_callable=AsyncMock) as mock_exec:
        mock_client.chat.completions.create = AsyncMock(
            side_effect=[tool_response, final_response]
        )
        mock_exec.return_value = [{"title": "Dune", "url": "https://example.com", "snippet": "info"}]
        from backend.agent import run_agent
        messages = [{"role": "user", "content": "Find movies"}]
        events = [e async for e in run_agent(messages)]

    step_events = [e for e in events if e["type"] == "step"]
    assert len(step_events) == 1
    assert step_events[0]["tool"] == "web_search"


@pytest.mark.asyncio
async def test_agent_stops_at_max_iterations():
    """Agent should call LLM for a summary and stop after max_iterations."""
    tool_call = _make_tool_call("call_x", "web_search", {"query": "test"})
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
        mock_exec.return_value = []
        from backend.agent import run_agent
        messages = [{"role": "user", "content": "loop forever"}]
        events = [e async for e in run_agent(messages, max_iterations=2)]

    answer_events = [e for e in events if e["type"] == "answer"]
    assert len(answer_events) == 1
    assert "found" in answer_events[0]["text"].lower()
