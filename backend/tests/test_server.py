"""Tests for the HTTP API, with an in-memory checkpointer and trace store instead of Supabase."""
import asyncio
import json
import threading

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from app import data, limits, server
from app.agent import build_agent
from app.server import create_app, end_turn, start_turn
from tests.fakes import FakeModel, ai

VERIFY_AVA = ("verify_identity", {"email": "ava@acme.test", "pin": "1111"})
SESSION = "s-server-0001"


@pytest.fixture(autouse=True)
def fresh_log():
    data.reset()
    limits.HITS.clear()


def client_for(*replies, spend=0.0):
    traces = {}
    agent = build_agent([("fake", FakeModel(responses=list(replies)))], InMemorySaver())
    app = create_app(
        agent,
        save_trace=lambda session_id, turn, record: traces.setdefault(session_id, {}).__setitem__(turn, record),
        load_traces=lambda session_id: [traces[session_id][turn] for turn in sorted(traces.get(session_id, {}))],
        spend_today=lambda: spend,
    )
    return TestClient(app), traces


def events_of(response):
    return [json.loads(line[len("data: "):]) for line in response.text.splitlines() if line.startswith("data: ")]


def test_chat_streams_sse_ending_in_done_and_saves_one_trace():
    client, traces = client_for(ai("Hello! How can I help?"))
    response = client.post("/chat", json={"session_id": SESSION, "text": "hi"})
    assert response.headers["content-type"].startswith("text/event-stream")
    done = events_of(response)[-1]
    assert done["type"] == "done" and done["session"]["turns"] == 1
    assert list(traces[SESSION]) == [1]


def test_the_session_endpoint_remembers_the_first_turn():
    client, _ = client_for(ai(calls=[VERIFY_AVA]), ai("Thanks, Ava."))
    client.post("/chat", json={"session_id": SESSION, "text": "ava@acme.test, PIN 1111"})
    body = client.get(f"/sessions/{SESSION}").json()
    assert body["facts"]["customer_id"] == "C-1001"
    assert [message["role"] for message in body["messages"]] == ["user", "assistant"]


def test_an_unknown_session_returns_an_empty_history():
    client, _ = client_for(ai("unused"))
    body = client.get("/sessions/brand-new-session").json()
    assert body["messages"] == [] and body["traces"] == [] and body["totals"]["turns"] == 0


@pytest.mark.parametrize("body", [
    {"session_id": SESSION, "text": ""},
    {"session_id": SESSION, "text": "   "},
    {"session_id": SESSION, "text": "x" * 2001},
    {"session_id": "../etc", "text": "hi"},
])
def test_bad_requests_are_refused_before_the_agent_runs(body):
    client, traces = client_for(ai("unused"))
    assert client.post("/chat", json=body).status_code == 422
    assert traces == {}


def test_the_turn_cap_returns_429(monkeypatch):
    monkeypatch.setattr(server, "MAX_TURNS_PER_SESSION", 1)
    client, _ = client_for(ai("one"), ai("two"))
    client.post("/chat", json={"session_id": SESSION, "text": "first"})
    assert client.post("/chat", json={"session_id": SESSION, "text": "second"}).status_code == 429


def test_a_new_turn_stops_the_running_one_and_takes_over():
    first = start_turn("s-cancel-0001")
    second = {}
    waiter = threading.Thread(target=lambda: second.update(stop=start_turn("s-cancel-0001")))
    waiter.start()
    assert first.wait(timeout=5)  # the new turn asked the running one to stop
    end_turn("s-cancel-0001", first)
    waiter.join(timeout=5)
    assert second["stop"] is not None and not second["stop"].is_set()
    end_turn("s-cancel-0001", second["stop"])


def test_a_dropped_connection_does_not_keep_the_session_locked(monkeypatch):
    monkeypatch.setattr(server, "TURN_WAIT_SECONDS", 1)
    client, _ = client_for(ai("first reply"), ai("second reply"))
    chat = next(route.endpoint for route in client.app.routes if getattr(route, "path", "") == "/chat")
    dropped = chat(server.ChatRequest(session_id=SESSION, text="first"))
    loop = asyncio.new_event_loop()
    loop.run_until_complete(anext(dropped.body_iterator))  # the browser reads one event, then hangs up
    events = events_of(client.post("/chat", json={"session_id": SESSION, "text": "second"}))
    loop.close()
    assert events[-1]["type"] == "done"


def test_a_visitor_over_the_rate_limit_gets_429(monkeypatch):
    monkeypatch.setitem(server.RATE_LIMITS, "chat", [(1, 60)])
    client, _ = client_for(ai("one"), ai("two"))
    assert client.post("/chat", json={"session_id": SESSION, "text": "first"}).status_code == 200
    assert client.post("/chat", json={"session_id": "s-other-0001", "text": "second"}).status_code == 429


def test_chat_stops_once_the_daily_budget_is_spent():
    client, traces = client_for(ai("unused"), spend=999.0)
    response = client.post("/chat", json={"session_id": SESSION, "text": "hi"})
    assert response.status_code == 503 and traces == {}
