"""Voice: the backend's two small jobs for Deepgram. The audio itself never passes through here.

    browser ── GET /voice/token ──► deepgram_token() ──► POST /v1/auth/grant ──► a 60-second key
    browser ── wss://api.deepgram.com/v1/listen, with that key ──► live transcripts (no backend hop)
    browser ── POST /voice/tts {sentence} ──► speech() ──► POST /v1/speak ──► mp3 for that sentence

A voice turn is an ordinary chat turn: the final transcript goes to POST /chat with mode "voice",
so voice and chat share one agent and one memory. Replies are spoken a sentence at a time, so each
clip is small enough to return whole; streaming the bytes would save little and add failure modes.

Endpoints checked against Deepgram's API on 2026-12-02: /v1/auth/grant (needs a key with the
Member role or higher), /v1/speak, and /v1/listen with the ["bearer", token] WebSocket subprotocol.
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
