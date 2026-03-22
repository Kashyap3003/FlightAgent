# Browser Agent — Design Spec
**Date:** 2026-03-14
**Domain:** Movies (Phase 1); extensible to flights, hotels, etc.

---

## Overview

A conversational AI agent that uses real browser automation to find movies, rank options, and assist with booking up to the payment step. The user interacts via a React chat UI; the backend uses OpenAI GPT-4o (tool use) to reason and drive a Playwright browser.

---

## Architecture

```
User
 │
 ▼
React Chat UI  ──── SSE stream ────►  FastAPI Backend
                                           │
                                           ▼
                                      Agent Loop
                                           │
                              ┌────────────┼────────────┐
                              ▼            ▼            ▼
                         OpenAI API   Playwright   Session Store
                         (GPT-4o)     (browser)    (in-memory)
                         tool use
```

**Key choices:**
- **SSE (Server-Sent Events)** for streaming agent progress to the UI — one-directional stream is sufficient, simpler than WebSockets. Because the `/chat` endpoint uses `POST` (to send the message body), native `EventSource` cannot be used; the `useSSE.ts` hook must use `fetch` + `ReadableStream`.
- **Headless Playwright** (Chromium) with `playwright-stealth` (`pip install playwright-stealth`) applied to reduce bot-detection risk. If a CAPTCHA or hard bot-block is detected, the agent retries the same query on an alternate allowed site rather than switching to headed mode (headed mode is not reliable in server environments).
- **In-memory session store** — conversation history and browser instance keyed by session ID. No database required for Phase 1.
- **OpenAI GPT-4o** — used for reasoning and tool-use loop. The LLM decides which site to navigate based on the user's query and inferred location; no hardcoded site routing.

---

## Environment & Configuration

Required environment variables (`.env` at repo root, template committed as `.env.example`):

```
OPENAI_API_KEY=sk-...
PLAYWRIGHT_BROWSER=chromium        # chromium | firefox | webkit
SESSION_TTL_SECONDS=1800           # 30 minutes
AGENT_MAX_ITERATIONS=15            # max tool-call loop iterations per user message
EXTRACT_MAX_CHARS=8000             # max characters returned by extract_content()
NAVIGATION_TIMEOUT_MS=10000        # Playwright navigation timeout in milliseconds
```

Local dev: run `playwright install chromium` after `pip install -r requirements.txt`.

To run both services:
```bash
# Terminal 1 — backend
cd backend && uvicorn main:app --reload --port 8000

# Terminal 2 — frontend
cd frontend && npm install && npm run dev
```

---

## Components

### 1. React Chat UI (`frontend/`)

- Single chat window with streaming message display (SSE).
- Shows a "thinking" indicator while the agent is executing browser tools.
- Each agent message includes: plain text response + collapsible "steps taken" section showing each tool call and its brief result.
- Built with Vite + TypeScript.
- `useSSE.ts` hook connects to `POST /chat` and processes the event stream (see SSE Event Schema below).

### 2. FastAPI Backend (`backend/`)

- `POST /chat` — accepts `{session_id?, message}`, returns an SSE stream. If `session_id` is absent, the server creates a new session, generates a UUID, and emits a `session` event as the very first SSE event. If `session_id` is present, no `session` event is emitted (the client already knows the ID).
- No other endpoints in Phase 1.
- Each session's agent loop is serialized — concurrent requests on the same session are rejected with `HTTP 409 Conflict`.

### 3. Agent Core (`backend/agent.py`)

- Builds message history + tool definitions, calls OpenAI API in a ReAct-style loop.
- Loop: OpenAI returns tool call → execute tool → append result to messages → emit step SSE event → call OpenAI again.
- Loop exits when OpenAI returns a plain text response (final answer) OR when `AGENT_MAX_ITERATIONS` is reached (in which case the agent summarizes what it found so far).
- Vision path: when `screenshot()` is called, the base64 PNG is appended to the next OpenAI message as a `content` array item of type `image_url` (data URI format), enabling GPT-4o vision reasoning.

### 4. Browser Tools (`backend/tools/`)

**`browser.py`** — owns all Playwright lifecycle: launching the browser, creating pages, applying stealth, and closing both page and browser on teardown. `session.py` holds a reference to the `Page` object but never calls Playwright directly — it delegates all open/close operations to `browser.py`.

**`actions.py`** — implements the five tools exposed to the OpenAI tool-use API:

The `navigate` tool validates the destination domain against an allowlist before navigating. Initial allowlist (hardcoded in `actions.py`, easy to extend): `google.com`, `bookmyshow.com`, `fandango.com`, `imdb.com`, `rottentomatoes.com`. Navigation uses `NAVIGATION_TIMEOUT_MS` from env.

| Tool | Signature | Description |
|---|---|---|
| `navigate` | `navigate(url: str)` | Navigate to an allowed URL; returns page title and final URL after redirects. Returns an error string if domain is not in allowlist. |
| `click` | `click(selector: str)` | Click an element. `selector` is always a CSS selector; the system prompt instructs the LLM to prefer text-based selectors like `button:has-text("Buy")` (Playwright syntax) |
| `type` | `type(selector: str, text: str)` | Clear and type text into an input field |
| `extract_content` | `extract_content()` | Return visible page text, truncated to `EXTRACT_MAX_CHARS` characters. Strips scripts, styles, and hidden elements. Returns `{text: str, url: str, title: str}` |
| `screenshot` | `screenshot()` | Capture current page as base64 PNG string; the agent loop injects it into the next OpenAI message as a vision `image_url` content block |

### 5. Session Store (`backend/session.py`)

- In-memory dict: `session_id (UUID) → {messages: list, page: Page, last_active: float, locked: bool}`.
- `locked` flag serializes concurrent requests to the same session.
- A FastAPI background task runs every 60 seconds, closes browser pages and removes sessions where `time() - last_active > SESSION_TTL_SECONDS`.
- Browser page persists across turns so context (cookies, current URL) carries over.

---

## SSE Event Schema

All events are newline-delimited JSON sent as `data: <json>\n\n`.

| Event type | Fields | Description |
|---|---|---|
| `session` | `{type, session_id}` | First event; only emitted when a new session is created (no `session_id` in request) |
| `step` | `{type, tool, summary}` | Emitted after each tool call; `summary` is a one-line human-readable description |
| `answer` | `{type, text}` | Final agent response text; emitted in one event (no chunking in Phase 1) |
| `done` | `{type}` | Terminal event; signals the stream is complete. UI should close the connection on receipt. |
| `error` | `{type, message}` | Agent or server error; also followed by a `done` event |

Example stream (new session):
```
data: {"type":"session","session_id":"abc-123"}

data: {"type":"step","tool":"navigate","summary":"Navigated to Google Movies"}

data: {"type":"step","tool":"extract_content","summary":"Extracted 12 movie listings"}

data: {"type":"answer","text":"Here are the top sci-fi movies tonight in Mumbai..."}

data: {"type":"done"}
```

Example stream (error case):
```
data: {"type":"error","message":"All allowed sites blocked. Please try again later."}

data: {"type":"done"}
```

---

## Data Flow

### Movie search
```
User: "Sci-fi movies tonight in Mumbai"
  → Agent: navigates to Google search ("sci-fi movies tonight Mumbai showtimes")
  → Extracts visible listings
  → Ranks by: IMDb/Google rating (descending) → earliest showtime after current time → price (if available)
  → Returns: top 3 options with title, theater, showtime, rating, and booking URL
```

### Booking assist (up to payment)
```
User: "Book 2 tickets for Dune at 7pm at PVR"
  → Agent: navigates to BookMyShow (India) or Fandango (US) based on prior context
  → Searches for movie + theater + showtime
  → Asks user: "Any seating preference? (front / middle / back / no preference)"
  → Selects seats, fills ticket count
  → Stopping condition: agent stops when it detects a payment form or payment URL pattern
    (heuristic: page contains a field of type="card-number" or "cvv", or URL matches
    known checkout patterns like /payment, /checkout, /pay). If seat selection and
    payment appear on the same page, agent stops before filling any payment fields.
  → Returns: "Ready — here's the checkout link to complete your booking: [url]"
```

### Site selection (LLM-driven with validation)
The system prompt instructs GPT-4o to:
1. Infer user location from query context (city name, country hint, prior messages).
2. Choose a site: India → BookMyShow; US → Fandango; unknown/global → Google Movies.
3. Always navigate to a known domain (bookmyshow.com, fandango.com, google.com). If the LLM generates an unrecognised domain, the `navigate` tool validates it against an allowlist and returns an error, prompting the agent to retry with a valid URL.

---

## Error Handling

| Scenario | Behavior |
|---|---|
| URL not in allowlist | Tool returns error; agent retries with a valid domain |
| CAPTCHA / bot detection | Agent retries query on an alternate allowed site; informs user if all allowed sites fail |
| Element not found | Agent calls `screenshot()`, re-evaluates visually, retries once |
| OpenAI API error | `error` SSE event sent to UI with message |
| Navigation timeout (10s) | Agent reports partial results found so far |
| Session expired / browser crash | New browser page auto-created on next message |
| `AGENT_MAX_ITERATIONS` reached | Agent summarizes findings and stops cleanly |
| Concurrent request to locked session | `HTTP 409 Conflict` returned immediately |

---

## Project Structure

```
movie_agent/
├── frontend/                   # React chat UI (Vite + TypeScript)
│   ├── package.json
│   └── src/
│       ├── App.tsx
│       ├── components/
│       │   ├── ChatWindow.tsx
│       │   └── MessageBubble.tsx
│       └── hooks/
│           └── useSSE.ts       # SSE connection + event parsing
├── backend/
│   ├── main.py                 # FastAPI app, /chat SSE endpoint, session cleanup task
│   ├── agent.py                # OpenAI GPT-4o tool-use loop + vision injection
│   ├── session.py              # In-memory session store with TTL + locking
│   └── tools/
│       ├── browser.py          # Playwright browser/page lifecycle + stealth
│       └── actions.py          # navigate, click, type, extract_content, screenshot
├── .env.example                # Template for required environment variables
└── requirements.txt            # Python deps: fastapi, uvicorn, openai, playwright, playwright-stealth
```

---

## Out of Scope (Phase 1)

- Flights, hotels, or other domains (Phase 2+)
- User accounts / persistent history across sessions
- Payment processing
- Mobile app
- Multi-user / multi-tenant support
- Proxy rotation or advanced anti-bot measures beyond stealth mode

---

## Success Criteria

- User can ask for movies in natural language and receive ranked options with showtimes
- Agent navigates real sites and extracts live data (not hardcoded/mocked)
- Booking flow completes up to (but not including) payment
- Responses stream progressively — user sees each tool step in real time
- Conversation context carries across turns within a session
- Agent stops cleanly at `AGENT_MAX_ITERATIONS` rather than looping indefinitely
