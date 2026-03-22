import json
import logging
from datetime import datetime, timezone
from typing import AsyncGenerator

from openai import AsyncOpenAI

import backend.config as config
from backend.tools.actions import web_search, get_page_content, TOOL_DEFINITIONS

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

client = AsyncOpenAI(api_key=config.OPENAI_API_KEY)

SYSTEM_PROMPT_TEMPLATE = """You are a flight-finding assistant with live web search capabilities. You MUST use your search tools to fetch real-time flight data — never tell the user to search themselves.

## CONTEXT
- Today's date: {today}
- User's country: {country}

## SEARCH RULES — MANDATORY
- EVERY web_search query MUST include "{country}" or the specific cities/airports mentioned by the user.
- EVERY web_search query MUST include the travel date or "{year}" for time-sensitive queries.
- Use specific search strategies for best results:
  - For flight prices: search "flights [origin] to [destination] [date] cheap" or "Google Flights [origin] to [destination] [date]"
  - For availability: search "[airline] flights [route] [date]"
  - For comparison: do multiple searches — one for aggregators (Google Flights, Skyscanner, Kayak) and one for airlines directly.
- Example: user says "flights from Delhi to Mumbai tomorrow" → search "flights Delhi DEL to Mumbai BOM {tomorrow_date} cheap fares {year}" NOT "flights Delhi to Mumbai".
- Example: user says "cheapest flights to Goa" → search "cheapest flights to Goa from {country} {month} {year}" NOT "cheapest flights to Goa".
- NEVER omit cities/airports. NEVER omit dates for flight queries.
- Include airport codes (DEL, BOM, BLR, CCU, GOI, etc.) when you know them to improve search accuracy.

## CRITICAL RULES
- ALWAYS call web_search() first. Never respond without using tools first.
- You have real web search. Use it. Do not say you cannot access the internet.
- Never ask the user to visit a URL themselves. You fetch the data for them.
- Do not apologize or explain limitations — just use the tools and fetch the data.
- When the user says "tomorrow", "next week", "this weekend", etc., calculate the actual date from today's date above.
- If the user doesn't specify a departure city, ask them. If they don't specify a date, search for the next available flights.

## Workflow
1. web_search() to find flight options — search results include summaries with pricing and schedule details.
2. Do at least 2 searches: one broad (e.g. "Google Flights Delhi to Goa March 25 2026") and one specific (e.g. "cheapest Delhi to Goa flights March 25 2026 IndiGo Air India").
3. Use get_page_content() ONLY on simple pages like airline blogs, travel comparison articles, or news. NEVER use it on booking sites (MakeMyTrip, Cleartrip, Skyscanner, etc.) — they block non-browser requests and will return 403 errors.
4. If get_page_content() returns a fetch error, do NOT retry the same URL. Use the data you already have from search results.
5. Synthesize results into a clear comparison table.

## Presenting Flight Results
ALWAYS present flights in a structured format with:
- **Airline** and flight number (if available)
- **Departure → Arrival** times
- **Duration** and **stops** (non-stop, 1 stop, etc.)
- **Price** (in user's local currency — INR for India)
- **Booking link** (to Google Flights, airline website, or aggregator)

Rank flights by: **price (lowest first)** → duration (shortest) → fewest stops.
Present the **top 5 options** minimum. Use a markdown table when possible.

## What you can help with
- Finding cheapest flights between cities
- Comparing airlines and prices for a route
- Finding flights for specific dates or flexible dates
- Multi-city / round-trip flight planning
- Flight duration and layover information
- Airline baggage policies and amenities
- Airport information and terminal details
- Travel tips for specific routes

Be concise and accurate. Present findings in a well-structured format. Do not say "I couldn't access" — just present what you found from search results."""


def _build_system_prompt() -> str:
    now = datetime.now(timezone.utc)
    from datetime import timedelta
    tomorrow = now + timedelta(days=1)
    return SYSTEM_PROMPT_TEMPLATE.format(
        today=now.strftime("%A, %B %d, %Y"),
        today_short=now.strftime("%B %d, %Y"),
        tomorrow_date=tomorrow.strftime("%B %d, %Y"),
        month=now.strftime("%B"),
        year=now.year,
        country=config.USER_COUNTRY,
    )


async def run_agent(
    messages: list,
    max_iterations: int = config.AGENT_MAX_ITERATIONS,
) -> AsyncGenerator[dict, None]:
    """
    Run the ReAct tool-use loop. Yields SSE event dicts: step, answer.
    Modifies `messages` in-place so session memory persists across turns.
    """
    system_prompt = _build_system_prompt()
    iterations = 0

    while iterations < max_iterations:
        iterations += 1

        logger.info("Calling OpenAI (iteration %d, %d messages)", iterations, len(messages))
        response = await client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "system", "content": system_prompt}] + messages,
            tools=TOOL_DEFINITIONS,
            tool_choice="auto",
        )
        choice = response.choices[0]
        logger.info("OpenAI finish_reason=%s tool_calls=%s", choice.finish_reason,
                    [tc.function.name for tc in (choice.message.tool_calls or [])])

        if choice.finish_reason == "stop":
            text = choice.message.content or ""
            logger.info("Agent final answer: %s", text[:200])
            messages.append({"role": "assistant", "content": text})
            yield {"type": "answer", "text": text}
            return

        tool_calls = choice.message.tool_calls or []
        messages.append(choice.message.model_dump(exclude_none=True))

        for tool_call in tool_calls:
            fn_name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)
            logger.info("Executing tool: %s args=%s", fn_name, args)

            result = await _execute_tool(fn_name, args)
            logger.info("Tool result preview: %s", str(result)[:200])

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
            {"role": "system", "content": system_prompt},
            *messages,
            {"role": "user", "content": "You've reached your action limit. Summarize what you found so far in a helpful way. If you found no results, say so clearly."},
        ],
    )
    summary_text = summary_response.choices[0].message.content or "Action limit reached with no results found."
    messages.append({"role": "assistant", "content": summary_text})
    yield {"type": "answer", "text": summary_text}


async def _execute_tool(fn_name: str, args: dict) -> str | list | dict:
    if fn_name == "web_search":
        return await web_search(args["query"], args.get("max_results", 8))
    elif fn_name == "get_page_content":
        return await get_page_content(args["url"])
    else:
        return f"Unknown tool: {fn_name}"


def _summarize(fn_name: str, args: dict, result: str | dict) -> str:
    if fn_name == "web_search":
        try:
            parsed = json.loads(result) if isinstance(result, str) else result
            count = len(parsed) if isinstance(parsed, list) else 0
            return f"Searched: \"{args.get('query')}\" ({count} results)"
        except (json.JSONDecodeError, TypeError):
            return f"Searched: \"{args.get('query')}\""
    elif fn_name == "get_page_content":
        text_len = len(result.get("text", "")) if isinstance(result, dict) else len(str(result))
        return f"Fetched page content ({text_len} chars)"
    return f"Called {fn_name}"
