"""Tunable settings for the agent, each with the reason for its value.

Everything a reviewer might want to change without reading the graph lives here:
model names, retry limits, prices and the wording of the step labels.
"""
import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Cheap, fast Gemini model; env override lets the owner swap models without code changes.
# "or" rather than a getenv default: a blank value copied from .env.example means use the default.
MODEL = os.getenv("MODEL") or "google_genai:gemini-3.5-flash-lite"
# A different provider, so one vendor outage doesn't take the agent down.
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL") or "openai:gpt-4.1-mini"

# A voice user will not wait longer than this for one model call.
LLM_TIMEOUT = 20
# Three tries ride out a rate-limit blip without making the user wait a minute.
LLM_TRIES = 3
# Seconds before the first retry; doubles on each later one.
RETRY_BASE = 1
# Enough for a verify, lookup, policy search and action with room to spare; stops runaway loops.
RECURSION_LIMIT = 24

# The mock data is fixed to this day so contract dates and tests never drift.
DEMO_TODAY = date(2026, 12, 1)

# USD per million (input, output) tokens, keyed by the bare model name.
# Source: https://aistudio.google.com/docs/pricing (gemini-3.5-flash-lite $0.30 in / $2.50 out,
# gemini-embedding-001 $0.15 in, no output charge) and https://developers.openai.com/api/docs/pricing
# (gpt-4.1-mini $0.40 in / $1.60 out), standard paid tier, checked 2026-12-02.
PRICES: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gpt-4.1-mini": (0.40, 1.60),
    "gemini-embedding-001": (0.15, 0.0),
}

# What the UI shows while a tool runs; {action} is filled in for apply_action.
TOOL_LABELS: dict[str, str] = {
    "verify_identity": "Verifying identity",
    "get_subscription": "Checking your plan",
    "get_contract_status": "Checking contract status",
    "search_policy": "Searching policies",
    "apply_action": "Applying {action}",
    "escalate_to_human": "Opening a ticket",
}

# Used in "The {system} didn't respond..." notes when a tool fails.
SYSTEM_NAMES: dict[str, str] = {
    "verify_identity": "identity service",
    "get_subscription": "billing system",
    "get_contract_status": "contracts system",
    "search_policy": "policy search",
    "apply_action": "billing system",
    "escalate_to_human": "ticketing system",
}

# The step shown inside search_policy while the grader reads the passages.
GRADE_LABEL = "Checking the passages answer the question"

# The course's embedding model, paid from the same Gemini credits as the agent.
EMBED_MODEL = "gemini-embedding-001"
# Its full size, and the size of policy_chunks.embedding: change both together, then re-run the
# ingest. There is no vector index (an exact scan of ~60 rows is fast), so pgvector's 2000-dim
# index limit doesn't apply.
EMBED_DIMS = 3072
# Four passages are enough to answer one question and keep the grader's prompt short.
TOP_K = 4
# Chosen by the retrieval eval (evals/results/retrieval.md), because each embedding model has its own
# score range. At 0.65: recall@4 1.00, 0 of 25 answerable questions blocked, 2 of 8 unanswerable
# ones let through (the grader catches both). 0.70 would block 2 answerable questions for 1 fewer.
MIN_SCORE = 0.65

# Tools that touch a customer's account, so they need a verified identity first.
ACCOUNT_TOOLS = {"get_subscription", "get_contract_status", "apply_action"}
# Every tool the guard checks before it runs: the account tools, plus verify_identity, whose email
# and PIN must come from the customer, never from the model.
GUARDED_TOOLS = ACCOUNT_TOOLS | {"verify_identity"}

# Resolved from this file, not the working directory, so ingest and tests find the policies
# wherever they are run from.
POLICY_DIR = Path(__file__).resolve().parent.parent / "policies"

# A public demo URL spends real API credit, so these keep one visitor from running up the bill.
MAX_INPUT_CHARS = 2000
MAX_TURNS_PER_SESSION = 40
# How long a new turn waits for the one it is cancelling to stop (barge-in), before giving up.
TURN_WAIT_SECONDS = 10
# The browser makes session ids with crypto.randomUUID(); anything else is refused before it
# reaches the database.
SESSION_PATTERN = r"^[A-Za-z0-9-]{8,64}$"
# The only site allowed to call the API from a browser. Blank in .env means the local dev server.
FRONTEND_ORIGIN = os.getenv("FRONTEND_ORIGIN") or "http://localhost:3000"

# Deepgram, for voice. The browser streams the mic straight to Deepgram's speech-to-text with a key
# that lasts TOKEN_TTL_SECONDS; the real key never leaves the server.
DEEPGRAM_URL = "https://api.deepgram.com"
# Deepgram's current general-purpose streaming model.
STT_MODEL = "nova-3"
# A clear, neutral English voice from the Aura 2 family.
TTS_MODEL = "aura-2-thalia-en"
# Long enough to open the socket; a leaked token is useless a minute later.
TOKEN_TTL_SECONDS = 60
# Replies are spoken a sentence at a time, so one request never needs more; it also caps abuse.
TTS_MAX_CHARS = 500
