"""Tunable settings, each with the reason for its value."""
import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# "or" so a blank value in .env falls back to the default.
MODEL = os.getenv("MODEL") or "google_genai:gemini-3.5-flash-lite"
# Another provider, so one outage doesn't take the agent down.
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL") or "openai:gpt-4.1-mini"

# A voice user won't wait longer for one model call.
LLM_TIMEOUT = 20
LLM_TRIES = 3
# Seconds before the first retry; doubles each time.
RETRY_BASE = 1
# Room for verify, lookups, search and an action; stops runaway loops.
RECURSION_LIMIT = 24

# Fixed so contract dates and tests never drift.
DEMO_TODAY = date(2026, 12, 1)

# USD per million (input, output) tokens. Sources: aistudio.google.com/docs/pricing and
# developers.openai.com/api/docs/pricing, standard tier, checked 2026-12-02.
PRICES: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gpt-4.1-mini": (0.40, 1.60),
    "gemini-embedding-001": (0.15, 0.0),
}

TOOL_LABELS: dict[str, str] = {
    "verify_identity": "Verifying identity",
    "get_subscription": "Checking your plan",
    "get_contract_status": "Checking contract status",
    "search_policy": "Searching policies",
    "apply_action": "Applying {action}",
    "escalate_to_human": "Opening a ticket",
}

SYSTEM_NAMES: dict[str, str] = {
    "verify_identity": "identity service",
    "get_subscription": "billing system",
    "get_contract_status": "contracts system",
    "search_policy": "policy search",
    "apply_action": "billing system",
    "escalate_to_human": "ticketing system",
}

GRADE_LABEL = "Checking the passages answer the question"
SCREEN_LABEL = "Checking the message"
REVIEW_LABEL = "Checking the reply"

EMBED_MODEL = "gemini-embedding-001"
# Full size. No vector index at ~50 rows, so pgvector's 2000-dim index limit doesn't apply.
EMBED_DIMS = 3072
# evals/chunking_eval.py: recall reaches 1.00 only at k=4 with 400-character chunks.
TOP_K = 4
# evals/retrieval_eval.py: blocks no answerable question; the grader catches the 5 of 8 unanswerable
# ones that pass.
MIN_SCORE = 0.65

ACCOUNT_TOOLS = {"get_subscription", "get_contract_status", "apply_action"}
# verify_identity is guarded too: its email and PIN must come from the customer.
GUARDED_TOOLS = ACCOUNT_TOOLS | {"verify_identity"}

POLICY_FILE = Path(__file__).resolve().parent.parent / "policies" / "policy_document.md"
# evals/chunking_eval.py: 400 keeps recall at 1.00; 200 cuts answers in half, 800 doubles what's read.
CHUNK_CHARS = 400
CHUNK_OVERLAP = 60

MAX_INPUT_CHARS = 2000
MAX_TURNS_PER_SESSION = 40
# How long a new turn waits for the one it interrupts to stop.
TURN_WAIT_SECONDS = 10
SESSION_PATTERN = r"^[A-Za-z0-9-]{8,64}$"
# Supabase drops idle connections; testing every checkout instead would add ~70 ms per query.
IDLE_CHECK_SECONDS = 60
FRONTEND_ORIGIN = os.getenv("FRONTEND_ORIGIN") or "http://localhost:3000"

# (requests, seconds) per visitor IP. Generous, since offices share one IP; TTS is per sentence.
RATE_LIMITS: dict[str, list[tuple[int, int]]] = {
    "chat": [(20, 60), (200, 86_400)],
    "voice_token": [(10, 60)],
    "voice_tts": [(120, 60)],
}
# Stops all chat once today's model spend passes this, however many IPs send messages.
DAILY_BUDGET_USD = float(os.getenv("DAILY_BUDGET_USD") or 5)
# A header the host's proxy sets to the visitor's IP (Render: cf-connecting-ip). Blank uses the
# socket address. X-Forwarded-For isn't used: a client can write its own entries.
CLIENT_IP_HEADER = (os.getenv("CLIENT_IP_HEADER") or "").lower()

DEEPGRAM_URL = "https://api.deepgram.com"
STT_MODEL = "nova-3"
TTS_MODEL = "aura-2-thalia-en"
# Long enough to open the socket; useless if leaked a minute later.
TOKEN_TTL_SECONDS = 60
# Replies are spoken a sentence at a time.
TTS_MAX_CHARS = 500
