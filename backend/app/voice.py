"""Voice: a short-lived Deepgram key for the browser, and text-to-speech. Audio never passes through here.

    browser ─ GET /voice/token ─► deepgram_token ─► /v1/auth/grant ─► 60-second key
    browser ─ wss /v1/listen with that key ─► live transcripts, straight from Deepgram
    browser ─ POST /voice/tts ─► speech ─► /v1/speak ─► mp3 for one sentence
"""
import os

import httpx

from app.config import DEEPGRAM_URL, TOKEN_TTL_SECONDS, TTS_MODEL


def auth_header() -> dict:
    """The Authorization header for Deepgram, read from the environment at call time."""
    return {"Authorization": f"Token {os.environ['DEEPGRAM_API_KEY']}"}


def deepgram_token(client: httpx.Client) -> dict:
    """A short-lived key the browser can open the speech-to-text socket with, and how long it lasts."""
    response = client.post(f"{DEEPGRAM_URL}/v1/auth/grant", headers=auth_header(),
                           json={"ttl_seconds": TOKEN_TTL_SECONDS})
    response.raise_for_status()
    body = response.json()
    return {"key": body["access_token"], "expires_in": body.get("expires_in", TOKEN_TTL_SECONDS)}


def speech(client: httpx.Client, text: str) -> bytes:
    """One sentence spoken as mp3 audio."""
    response = client.post(f"{DEEPGRAM_URL}/v1/speak", headers=auth_header(),
                           params={"model": TTS_MODEL, "encoding": "mp3"}, json={"text": text})
    response.raise_for_status()
    return response.content
