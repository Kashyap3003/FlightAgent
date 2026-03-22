# Flight Agent

An AI-powered flight search assistant that finds real-time flight data using live web search. Built with a FastAPI backend (GPT-4o + LangSearch API) and a React TypeScript frontend with SSE streaming.

![Flight Agent UI](https://img.shields.io/badge/status-active-brightgreen) ![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue) ![React 19](https://img.shields.io/badge/react-19-61dafb)

## Demo

[Screencast from 21-03-26 09:56:46 PM IST.webm](https://github.com/user-attachments/assets/70be4c43-d7e9-436c-a6f2-164ad630841b)


## Features

- **Real-time flight search** — finds live prices, schedules, and availability using web search
- **Structured results** — presents flights in markdown tables ranked by price, duration, and stops
- **Multi-search strategy** — runs multiple searches (aggregators + airlines) for accuracy
- **Conversational** — remembers context across messages within a session
- **SSE streaming** — streams agent progress (search steps, final answer) to the UI in real time
- **Markdown rendering** — tables, links, bold, headers all render properly in chat

## Architecture

```
Frontend (React + Vite)          Backend (FastAPI)
┌─────────────────────┐         ┌──────────────────────────────┐
│  Chat UI             │  SSE   │  /chat endpoint              │
│  useSSE hook     ────┼───────►│  Session store (in-memory)   │
│  Markdown rendering  │        │  Agent (ReAct loop)          │
│                      │◄───────┤    ├─ web_search (LangSearch)│
│                      │        │    └─ get_page_content (httpx)│
└─────────────────────┘         └──────────────────────────────┘
```

**Agent loop:** GPT-4o decides which tools to call → executes them → feeds results back → repeats until it has enough data → returns a structured answer.

## Tech Stack

| Layer    | Technology                                    |
|----------|-----------------------------------------------|
| LLM      | OpenAI GPT-4o                                |
| Search   | LangSearch API (free tier: 1,000 queries/day)|
| Backend  | FastAPI, uvicorn, httpx, BeautifulSoup        |
| Frontend | React 19, TypeScript, Vite, react-markdown    |
| Streaming| Server-Sent Events (SSE)                      |

## Getting Started

### Prerequisites

- Python 3.10+
- Node.js 18+
- [OpenAI API key](https://platform.openai.com/api-keys)
- [LangSearch API key](https://langsearch.com/dashboard) (free)

### Setup

1. **Clone the repository**
   ```bash
   git clone git@github.com:Hitarth-Jeavio/FlghtAgent.git
   cd FlghtAgent
   ```

2. **Configure environment variables**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and add your API keys:
   ```
   OPENAI_API_KEY=sk-your-key-here
   LANGSEARCH_API_KEY=ls-your-key-here
   USER_COUNTRY=India
   ```

3. **Install backend dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Install frontend dependencies**
   ```bash
   cd frontend
   npm install
   cd ..
   ```

### Running

Start the backend and frontend in separate terminals:

```bash
# Terminal 1 — Backend (port 8000)
uvicorn backend.main:app --reload --port 8000

# Terminal 2 — Frontend (port 5173)
cd frontend
npm run dev
```

Open **http://localhost:5173** in your browser.

### Running Tests

```bash
python -m pytest backend/tests/ -v
```

## Configuration

| Variable             | Default  | Description                           |
|----------------------|----------|---------------------------------------|
| `OPENAI_API_KEY`     | required | OpenAI API key                        |
| `LANGSEARCH_API_KEY` | required | LangSearch API key (free)             |
| `USER_COUNTRY`       | `India`  | Default country for localized results |
| `SESSION_TTL_SECONDS`| `1800`   | Session expiry (30 min)               |
| `AGENT_MAX_ITERATIONS`| `15`   | Max tool calls per user message       |
| `EXTRACT_MAX_CHARS`  | `8000`   | Max text extracted from pages         |

## Project Structure

```
├── backend/
│   ├── agent.py              # ReAct agent loop (GPT-4o + tools)
│   ├── main.py               # FastAPI server with SSE /chat endpoint
│   ├── config.py             # Environment configuration
│   ├── session.py            # In-memory session store with TTL
│   ├── tools/
│   │   └── actions.py        # web_search + get_page_content tools
│   └── tests/                # 23 tests (pytest + pytest-asyncio)
├── frontend/
│   └── src/
│       ├── App.tsx            # Main app layout
│       ├── hooks/useSSE.ts    # SSE streaming hook
│       ├── components/
│       │   ├── ChatWindow.tsx # Chat messages + input
│       │   └── MessageBubble.tsx # Markdown-rendered message
│       ├── types.ts           # TypeScript types
│       └── index.css          # Light theme styling
├── requirements.txt
├── .env.example
└── README.md
```

## How It Works

1. User sends a message (e.g., "Cheapest flights from Delhi to Goa next Friday")
2. Backend creates/retrieves a session and starts the agent loop
3. GPT-4o analyzes the request and calls `web_search` with optimized queries (includes airport codes, dates, country)
4. Agent runs **multiple searches** for better coverage — aggregators (Google Flights, Skyscanner) and airline-specific
5. Results are synthesized into a structured comparison table
6. Each step is streamed to the frontend via SSE
7. Final answer renders as formatted markdown with tables and booking links

## License

MIT
