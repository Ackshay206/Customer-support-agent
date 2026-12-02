"""Tests for the voice routes, with a fake Deepgram behind httpx.MockTransport."""
import httpx
import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from app.agent import build_agent
from app.server import create_app
from tests.fakes import FakeModel, ai


@pytest.fixture(autouse=True)
def deepgram_key(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")


def client_with(handler):
    agent = build_agent([("fake", FakeModel(responses=[ai("unused")]))], InMemorySaver())
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return TestClient(create_app(agent, lambda *args: None, lambda session_id: [], http=http))


def test_the_token_route_returns_a_short_lived_key():
    seen = {}

    def deepgram(request):
        seen.update(auth=request.headers["Authorization"], body=request.content)
        return httpx.Response(200, json={"access_token": "temp-123", "expires_in": 60})

    response = client_with(deepgram).get("/voice/token")
    assert response.json() == {"key": "temp-123", "expires_in": 60}
    assert seen["auth"] == "Token test-key" and b'"ttl_seconds":60' in seen["body"].replace(b" ", b"")


def test_a_deepgram_failure_is_a_friendly_502():
    response = client_with(lambda request: httpx.Response(403, json={"err_msg": "Insufficient permissions."})).get("/voice/token")
    assert response.status_code == 502
    assert response.json()["detail"] == "Voice is unavailable right now. You can keep typing."


def test_tts_returns_mp3_and_refuses_blank_or_long_text():
    client = client_with(lambda request: httpx.Response(200, content=b"ID3fake-mp3"))
    response = client.post("/voice/tts", json={"text": "Hello there."})
    assert response.headers["content-type"] == "audio/mpeg" and response.content == b"ID3fake-mp3"
    assert client.post("/voice/tts", json={"text": "  "}).status_code == 422
    assert client.post("/voice/tts", json={"text": "x" * 501}).status_code == 422
