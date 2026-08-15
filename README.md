# AI Travel Planner

A multi-agent travel planning backend built with **LangGraph** + **FastAPI**. A supervisor agent
routes a free-text travel request to specialist agents (flight, hotel, weather, budget), drafts an
itinerary, then **pauses for human approval** before producing the final plan. Session state is
persisted in Postgres so the approval step can be resumed later (e.g. after a page reload).

## Architecture

```
              ┌──────────────┐
  request ──▶ │  supervisor  │──▶ guardrail-rejected? ──▶ END
              └──────┬───────┘
                      │ (allowed)
        ┌─────────────┼─────────────┬─────────────┐
        ▼             ▼             ▼             ▼
   flight_agent   hotel_agent  weather_agent  budget_agent   (only the agents the
        └─────────────┴─────────────┴─────────────┘          supervisor selected)
                      │
                      ▼
              itinerary_agent
                      │
                      ▼
             human_approval  ◀── graph pauses here (interrupt),
                      │            resumed via the API once a human decides
                      ▼
             final_response_agent ──▶ END
```

| File | Responsibility |
|---|---|
| [state.py](state.py) | `TravelState` — the shared graph state schema |
| [config.py](config.py) | Loads env vars, builds the Groq LLM client |
| [mcp_client.py](mcp_client.py) | Wires up MCP servers/tools: Tavily search, Aviationstack flight data, local weather server |
| [agents.py](agents.py) | Node functions: supervisor, flight/hotel/weather/budget/itinerary agents, human approval (`interrupt()`), final response |
| [graph.py](graph.py) | Builds and compiles the `StateGraph`, wires the Postgres checkpointer |
| [api.py](api.py) | FastAPI routes exposing the graph to a frontend |
| [aviationstack-mcp/](aviationstack-mcp) | Vendored third-party MCP server providing flight/airport/airline data |
| [custom_weather_mcp_server.py](custom_weather_mcp_server.py) | Local MCP server wrapping the OpenWeatherMap API |
| [db/docker-compose.yml](db/docker-compose.yml) | Postgres (+ Adminer) used as the LangGraph checkpointer store |

`other_practices/` and `tools/` are earlier scratch implementations, not part of this app — ignore them.

## Prerequisites

- **Python 3.13+**
- **[uv](https://docs.astral.sh/uv/getting-started/installation/)** — required to run the vendored `aviationstack-mcp` server (`brew install uv`)
- **Docker** (or an existing Postgres 15 instance) — for the LangGraph checkpointer
- API keys:
  - [Groq](https://console.groq.com/keys) — LLM inference
  - [Tavily](https://app.tavily.com) — hotel/general search MCP
  - [Aviationstack](https://aviationstack.com/signup/free) — flight/airport/airline data (free tier works)
  - [OpenWeatherMap](https://home.openweathermap.org/api_keys) — weather MCP

## Setup

**1. Clone and create a virtual environment**

```bash
git clone <this-repo-url> multiAgent
cd multiAgent
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**2. Configure environment variables**

```bash
cp .env.example .env
```

Fill in `GROQ_API_KEY`, `TAVILY_API_KEY`, `AVIATIONSTACK_API_KEY`, and `WEATHER_API_KEY`.
`DATABASE_URL` already matches the Postgres credentials in `db/docker-compose.yml` — only
change it if you point at a different Postgres instance.

**3. Start Postgres** (used by the LangGraph checkpointer to persist sessions)

```bash
cd db
docker compose up -d
cd ..
```

**4. Run the API**

```bash
source venv/bin/activate
python3 -m uvicorn api:api --reload --port 8000
```

On startup, `graph.py` connects to Postgres and runs the checkpointer's table setup
automatically — no separate migration step needed.

**5. Verify**

- `GET http://localhost:8000/health` → `{"status": "ok"}`
- `GET http://localhost:8000/docs` → interactive Swagger UI for every route

> The `aviationstack-mcp` server is launched automatically by `uv run` (via `mcp_client.py`) the
> first time a flight-related tool is called — no separate process to start manually. `uv` will
> resolve its own dependencies from `aviationstack-mcp/pyproject.toml` on first run.

## API

All routes are defined in [api.py](api.py). Base URL: `http://localhost:8000`.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `POST` | `/api/sessions` | Start a planning run |
| `POST` | `/api/sessions/{thread_id}/resume` | Submit the human approval decision |
| `GET` | `/api/sessions/{thread_id}` | Poll/reload current session state |

### Example flow

```bash
# 1. Kick off planning — blocks until rejected or paused for approval
curl -s -X POST http://localhost:8000/api/sessions \
  -H "Content-Type: application/json" \
  -d '{"query": "5 days in Lisbon in October, budget-friendly, flying from NYC"}'
# → {"thread_id": "...", "status": "awaiting_approval", "draft_itinerary": "...", ...}

# 2. Approve (or reject with feedback) using the returned thread_id
curl -s -X POST http://localhost:8000/api/sessions/<thread_id>/resume \
  -H "Content-Type: application/json" \
  -d '{"approved": true, "feedback": ""}'
# → {"thread_id": "...", "status": "completed", "final_response": "..."}

# 3. Reload state later (e.g. after a page refresh)
curl -s http://localhost:8000/api/sessions/<thread_id>
```

Every response follows the same shape (`SessionResponse` in `api.py`) with a `status` of
`awaiting_approval`, `completed`, or `rejected` (the guardrail blocked the request — check
`final_response` for the reason).

## Known limitations

- **CORS is wide open** (`allow_origins=["*"]` in `api.py`) — fine for local dev, lock it down to
  your frontend's origin before deploying anywhere.
- **`POST /api/sessions` is synchronous and can take 10–60s** — it runs every selected agent
  (each doing an LLM call, some doing MCP tool calls) before returning. A frontend should show a
  loading state, not assume an instant response.
- The Postgres checkpointer is **required**, not optional — `graph.py` raises at startup if
  `DATABASE_URL` is unset, since the human-approval step can't pause/resume without it.

## Troubleshooting

- **`uv: command not found`** — install uv (`brew install uv` on macOS), required for the
  Aviationstack MCP server.
- **Checkpointer/connection errors on startup** — confirm Postgres is running
  (`docker compose ps` in `db/`) and `DATABASE_URL` matches its credentials.
- **`Tool 'X' not found` errors from an agent** — usually means an MCP server failed to start;
  check the API server logs for the underlying subprocess error, and confirm the relevant API key
  (Tavily/Aviationstack/OpenWeatherMap) is set in `.env`.


- **`Testing the webhook changes is it detect or not` 