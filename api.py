import logging
import uuid
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from graph import app as travel_graph

logger = logging.getLogger("travel_api")

api = FastAPI(title="AI Travel Planner API", version="1.0.0")

# Tighten allow_origins to your actual frontend URL(s) before shipping this.
api.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------

class StartSessionRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Free-text travel request")
    thread_id: Optional[str] = Field(
        None, description="Reuse an existing thread id; omit to start a new session"
    )


class ResumeSessionRequest(BaseModel):
    approved: bool
    feedback: str = ""


class SessionResponse(BaseModel):
    thread_id: str
    status: str  # "awaiting_approval" | "completed" | "rejected"
    supervisor_reasoning: Optional[str] = None
    selected_agents: Optional[list[str]] = None
    trip_constraints: Optional[dict[str, Any]] = None
    flight_results: Optional[str] = None
    hotel_results: Optional[str] = None
    weather_results: Optional[str] = None
    budget_results: Optional[str] = None
    draft_itinerary: Optional[str] = None
    approval_request: Optional[str] = None
    approved: Optional[bool] = None
    human_feedback: Optional[str] = None
    final_response: Optional[str] = None
    llm_calls: Optional[int] = None


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _response_from_values(thread_id: str, values: dict, interrupted: bool) -> SessionResponse:
    if interrupted:
        status = "awaiting_approval"
    elif values.get("itinerary"):
        status = "completed"
    else:
        status = "rejected"

    return SessionResponse(
        thread_id=thread_id,
        status=status,
        supervisor_reasoning=values.get("supervisor_reasoning"),
        selected_agents=values.get("selected_agents"),
        trip_constraints=values.get("trip_constraints"),
        flight_results=values.get("flight_results"),
        hotel_results=values.get("hotel_results"),
        weather_results=values.get("weather_results"),
        budget_results=values.get("budget_results"),
        draft_itinerary=values.get("itinerary"),
        approval_request=values.get("approval_request"),
        approved=values.get("approved"),
        human_feedback=values.get("human_feedback"),
        final_response=values.get("final_response"),
        llm_calls=values.get("llm_calls"),
    )


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------

@api.get("/health")
def health():
    return {"status": "ok"}


@api.post("/api/sessions", response_model=SessionResponse)
async def start_session(payload: StartSessionRequest):
    """Kick off a new travel-planning run. Blocks until the plan is either
    rejected by the guardrail or paused for human approval."""
    thread_id = payload.thread_id or str(uuid.uuid4())
    config = _config(thread_id)

    initial_state = {
        "messages": [HumanMessage(content=payload.query)],
        "user_query": payload.query,
        "llm_calls": 0,
    }

    try:
        result = await run_in_threadpool(travel_graph.invoke, initial_state, config)
    except Exception:
        logger.exception("Graph invocation failed for thread_id=%s", thread_id)
        raise HTTPException(status_code=502, detail="Travel planning pipeline failed.")

    interrupted = bool(result.get("__interrupt__"))
    return _response_from_values(thread_id, result, interrupted)


@api.post("/api/sessions/{thread_id}/resume", response_model=SessionResponse)
async def resume_session(thread_id: str, payload: ResumeSessionRequest):
    """Submit the human approval decision and resume the paused graph."""
    config = _config(thread_id)

    snapshot = await run_in_threadpool(travel_graph.get_state, config)
    if not snapshot.values:
        raise HTTPException(status_code=404, detail=f"No session found for thread_id={thread_id}")
    if not snapshot.interrupts:
        raise HTTPException(
            status_code=409,
            detail="This session is not currently awaiting human approval.",
        )

    resume_value = {"approved": payload.approved, "feedback": payload.feedback}

    try:
        result = await run_in_threadpool(
            travel_graph.invoke, Command(resume=resume_value), config
        )
    except Exception:
        logger.exception("Graph resume failed for thread_id=%s", thread_id)
        raise HTTPException(status_code=502, detail="Resuming the travel plan failed.")

    interrupted = bool(result.get("__interrupt__"))
    return _response_from_values(thread_id, result, interrupted)


@api.get("/api/sessions/{thread_id}", response_model=SessionResponse)
async def get_session(thread_id: str):
    """Poll the current state of a session (useful after a page refresh)."""
    config = _config(thread_id)
    snapshot = await run_in_threadpool(travel_graph.get_state, config)

    if not snapshot.values:
        raise HTTPException(status_code=404, detail=f"No session found for thread_id={thread_id}")

    interrupted = bool(snapshot.interrupts)
    return _response_from_values(thread_id, snapshot.values, interrupted)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:api", host="0.0.0.0", port=8000, reload=True)
