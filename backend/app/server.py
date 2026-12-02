"""The HTTP API: one streaming chat endpoint, the session history, and a health check.

    browser ── POST /chat ──────────► turn_events() ──► SSE: one "data: {json}" line per event
            ── GET /sessions/{id} ──► history + facts + saved traces (rebuilds the page on refresh)
            ── GET /health ─────────► is the database up, which models are configured
            ── GET /voice/token, POST /voice/tts ─► Deepgram (see voice.py)

Chat and voice both post to /chat with the same session id, so they share one LangGraph thread and
one memory. Endpoints are plain `def`: FastAPI runs them, and the streaming generator, in a thread,
so nothing here needs async.

One turn runs per session at a time. A new turn (the customer talking over the agent) sets the
running turn's stop flag and waits for its lock, so the old turn stops after its current step.
The lock lives in this process, so the server runs as a single worker.

Run it with:  uvicorn app.server:build --factory
"""
import json
import logging
import threading
from collections.abc import Callable, Iterator
from typing import Annotated, Literal

import httpx
from fastapi import FastAPI, HTTPException, Path
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from langgraph.graph.state import CompiledStateGraph
from pydantic import AfterValidator, BaseModel, Field

from app import db
from app.agent import FACT_KEYS, build_agent
from app.config import (
    FALLBACK_MODEL, FRONTEND_ORIGIN, MAX_INPUT_CHARS, MAX_TURNS_PER_SESSION, MODEL, SESSION_PATTERN,
    TTS_MAX_CHARS, TURN_WAIT_SECONDS,
)
from app.events import history, turn_events
from app.models import load_models
from app.voice import deepgram_token, speech

log = logging.getLogger(__name__)

# The events the drawer needs after a refresh; tokens are already in the conversation itself.
TRACE_TYPES = {"step", "trace", "sources", "check", "error"}

BUSY_MESSAGE = "A reply is still in progress. Try again in a moment."
VOICE_DOWN = "Voice is unavailable right now. You can keep typing."
LIMIT_MESSAGE = "This conversation has reached its limit. Start a new conversation."

# session id -> {"lock": the turn lock, "stop": the running turn's stop flag, or None}
TURNS: dict[str, dict] = {}


def not_blank(value: str) -> str:
    """The text without surrounding spaces; blank text is refused before it costs a model call."""
    if not value.strip():
        raise ValueError("text is blank")
    return value.strip()


class Debug(BaseModel):
    """The drawer's switches for forcing failures, so a reviewer can watch the fallbacks work."""
    fail_tool: str | None = None
    fail_model: Literal["primary", "all"] | None = None


class ChatRequest(BaseModel):
    """One customer message, typed or spoken."""
    session_id: str = Field(pattern=SESSION_PATTERN)
    text: Annotated[str, Field(min_length=1, max_length=MAX_INPUT_CHARS), AfterValidator(not_blank)]
    mode: Literal["chat", "voice"] = "chat"
    debug: Debug = Debug()


class SpeakRequest(BaseModel):
    """One sentence of the agent's reply to speak aloud."""
    text: Annotated[str, Field(min_length=1, max_length=TTS_MAX_CHARS), AfterValidator(not_blank)]


def start_turn(session_id: str) -> threading.Event | None:
    """The new turn's stop flag, after stopping the running turn; None if it didn't stop in time."""
    entry = TURNS.setdefault(session_id, {"lock": threading.Lock(), "stop": None})
    if entry["stop"] is not None:
        entry["stop"].set()
    if not entry["lock"].acquire(timeout=TURN_WAIT_SECONDS):
        return None
    entry["stop"] = threading.Event()
    return entry["stop"]


def end_turn(session_id: str, stop: threading.Event) -> None:
    """Release the session for the next turn."""
    entry = TURNS[session_id]
    if entry["stop"] is stop:
        entry["stop"] = None
    entry["lock"].release()


def turns_so_far(messages: list) -> int:
    """How many customer messages the thread holds."""
    return sum(message.type == "human" for message in messages)


def totals_of(traces: list[dict]) -> dict:
    """Session totals for the drawer, summed over the saved turn traces."""
    turns = [trace["totals"] for trace in traces]
    count = len(turns)
    return {
        "turns": count,
        "input_tokens": sum(turn.get("input_tokens", 0) for turn in turns),
        "output_tokens": sum(turn.get("output_tokens", 0) for turn in turns),
        "cost": round(sum(turn.get("cost", 0.0) for turn in turns), 6),
        "avg_ms": int(sum(turn.get("ms", 0) for turn in turns) / count) if count else 0,
    }


def sse(event: dict) -> str:
    """One event as a Server-Sent Events line."""
    return f"data: {json.dumps(event)}\n\n"


def create_app(
    agent: CompiledStateGraph,
    save_trace: Callable[[str, int, dict], None],
    load_traces: Callable[[str], list[dict]],
    check_db: Callable[[], bool] = lambda: True,
    http: httpx.Client | None = None,
) -> FastAPI:
    """The API around an agent and a place to keep traces; tests pass in-memory versions of both."""
    app = FastAPI(title="Lumen support agent")
    # One client for Deepgram, reusing connections; tests pass one with a fake transport.
    client = http or httpx.Client(timeout=10)
    app.add_middleware(CORSMiddleware, allow_origins=[FRONTEND_ORIGIN], allow_methods=["GET", "POST"],
                       allow_headers=["*"])

    def session_totals(session_id: str, turn: int, record: dict) -> dict:
        """Save this turn's trace and return the session totals; a failed save must not break the turn."""
        try:
            save_trace(session_id, turn, record)
            return totals_of(load_traces(session_id))
        except Exception:  # the boundary: the drawer loses a row, the customer still gets the reply
            log.exception("could not save the trace for session %s", session_id)
            return totals_of([record])

    def stream_turn(request: ChatRequest, turn: int) -> Iterator[str]:
        """The SSE lines for one turn, holding the session's turn lock for as long as it runs."""
        stop = start_turn(request.session_id)
        if stop is None:
            yield sse({"type": "error", "kind": "busy", "message": BUSY_MESSAGE, "recoverable": True})
            return
        saved = []
        try:
            debug = request.debug.model_dump(exclude_none=True)
            for event in turn_events(agent, request.session_id, request.text, request.mode, debug, stop):
                if event["type"] in TRACE_TYPES:
                    saved.append(event)
                if event["type"] == "done":
                    # The turn number lets the UI pair a trace with its turn even if a cancelled turn saved none.
                    record = {"turn": turn, "mode": request.mode, "events": saved, "totals": event["turn"]}
                    event = event | {"session": session_totals(request.session_id, turn, record)}
                yield sse(event)
        finally:
            end_turn(request.session_id, stop)

    @app.post("/chat")
    def chat(request: ChatRequest) -> StreamingResponse:
        """Stream the agent's reply to one message as SSE events."""
        state = agent.get_state({"configurable": {"thread_id": request.session_id}})
        done = turns_so_far(state.values.get("messages", []))
        if done >= MAX_TURNS_PER_SESSION:
            raise HTTPException(status_code=429, detail=LIMIT_MESSAGE)
        return StreamingResponse(stream_turn(request, done + 1), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/sessions/{session_id}")
    def session(session_id: str = Path(pattern=SESSION_PATTERN)) -> dict:
        """Everything the page needs to redraw a conversation after a refresh; empty for a new session."""
        values = agent.get_state({"configurable": {"thread_id": session_id}}).values
        traces = load_traces(session_id)
        return {
            "messages": history(values.get("messages", [])),
            "facts": {key: values.get(key) for key in FACT_KEYS},
            "traces": traces,
            "totals": totals_of(traces),
        }

    @app.get("/health")
    def health() -> dict:
        """Whether the database answers, and which models the agent will use."""
        return {"ok": True, "db": check_db(), "models": [MODEL, FALLBACK_MODEL]}

    @app.get("/voice/token")
    def voice_token() -> dict:
        """A short-lived Deepgram key for the browser's speech-to-text socket."""
        try:
            return deepgram_token(client)
        except Exception:  # the boundary: no voice is a 502 with a message, never a crash
            log.exception("could not get a Deepgram token")
            raise HTTPException(status_code=502, detail=VOICE_DOWN)

    @app.post("/voice/tts")
    def voice_tts(request: SpeakRequest) -> Response:
        """One sentence of the reply as mp3 audio."""
        try:
            audio = speech(client, request.text)
        except Exception:  # the boundary: the reply text is still on screen without the audio
            log.exception("text-to-speech failed")
            raise HTTPException(status_code=502, detail=VOICE_DOWN)
        return Response(content=audio, media_type="audio/mpeg")

    return app


def build() -> FastAPI:
    """The real app: Supabase for memory and traces, Gemini with a GPT fallback."""
    db.setup()
    agent = build_agent(load_models(), db.checkpointer())
    return create_app(agent, db.save_trace, db.load_traces, db.check)
