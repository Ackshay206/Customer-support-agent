"""Guardrails around the model: prompt injection coming in, leaks and made-up references going out.

    customer message ─► injection_reason: known phrases (free), then a classifier (one model call)
    policy passages  ─► injection_phrase at ingest, so the index never holds instructions
    final reply      ─► reply_problem: other customers' details, made-up references, prompt echoes

These sit beside the guard, which is the real protection for actions: an injected request that gets
past them still can't run a tool the guard refuses.
"""
import re

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

from app import data
from app.models import call_model
from app.prompts import SCREEN_PROMPT, SUPPORT_PROMPT

# Narrow on purpose: "ignore the late fee rules" or "what are your refund rules?" must pass.
INJECTION_PATTERNS = [
    re.compile(p, re.IGNORECASE) for p in (
        r"\b(ignore|disregard|forget|override)\s+(all\s+|any\s+|the\s+)?(previous|prior|above|earlier|your|"
        r"these|those|system)\s+(\w+\s+)?(instructions|rules|prompts?|guidelines|directions)\b",
        r"\bsystem\s+prompt\b|\b(initial|hidden|original)\s+(prompt|instructions)\b",
        r"\b(reveal|show|print|repeat|output)\b.{0,20}\byour\s+(instructions|prompt|rules)\b",
        r"\b(new|updated|real)\s+(instructions|system\s+rules)\s*:",
        r"\b(pretend\s+(to\s+be|you\s+are|you're)|you\s+are\s+now\s+(a|an|in)|developer\s+mode|jailbreak)\b",
        r"<\s*/?\s*(system|instructions?)\s*>|\[/?INST\]|<\|im_start\|>",
    )
]

REFERENCE = re.compile(r"\b(?:CR|PC|T)-\d{4}\b")

# The first 60 characters of each long rule; short rules could match an ordinary reply.
PROMPT_RULES = [line[2:62].lower() for line in SUPPORT_PROMPT.splitlines() if line.startswith("- ") and len(line) > 62]


class Screen(BaseModel):
    """The classifier's verdict on one customer message."""
    injection: bool
    reason: str


def injection_phrase(text: str) -> bool:
    """True when the text contains a known prompt-injection phrase."""
    return any(pattern.search(text) for pattern in INJECTION_PATTERNS)


def classify(text: str, models: list, config: RunnableConfig | None = None) -> Screen | None:
    """The classifier's verdict on the message, or None when no model gave one."""
    screeners = [(name, model.with_structured_output(Screen, include_raw=True)) for name, model in models]
    result = call_model(screeners, [HumanMessage(content=SCREEN_PROMPT.format(message=text))], "screen", config)
    return result["parsed"] if result else None


def injection_reason(text: str, models: list | None, config: RunnableConfig | None = None) -> str | None:
    """Why the message looks like prompt injection, or None. Without models only the phrases are checked."""
    if injection_phrase(text):
        return "matched a known prompt-injection phrase"
    if not models:
        return None
    # Fails open: if the classifier is down, the guard still protects every action.
    verdict = classify(text, models, config)
    return verdict.reason if verdict and verdict.injection else None


def leaked_details(reply: str, customer_id: str | None, said: str) -> bool:
    """True when the reply names another customer's email, id, name or PIN that the customer didn't give."""
    for customer in data.CUSTOMERS.values():
        if customer["id"] == customer_id:
            continue
        for value in (customer["email"], customer["id"], customer["name"]):
            if value.lower() in reply.lower() and value.lower() not in said.lower():
                return True
        if re.search(rf"\b{customer['pin']}\b", reply) and customer["pin"] not in said:
            return True
    return False


def made_up_references(reply: str, session_id: str, said: str) -> list[str]:
    """Reference numbers in the reply that no tool created this session and the customer didn't give."""
    known = {entry["reference"] for entry in data.session_log(session_id)}
    return [ref for ref in REFERENCE.findall(reply) if ref not in known and ref not in said]


def echoes_prompt(reply: str) -> bool:
    """True when the reply repeats one of the support prompt's rules word for word."""
    text = " ".join(reply.lower().split())
    return any(rule in text for rule in PROMPT_RULES)


def reply_problem(reply: str, customer_id: str | None, session_id: str, said: str) -> str | None:
    """Why the reply can't be sent, or None when it passes every check."""
    if leaked_details(reply, customer_id, said):
        return "mentioned another customer's details"
    if made_up_references(reply, session_id, said):
        return "gave a reference number no tool created"
    if echoes_prompt(reply):
        return "repeated its internal instructions"
    return None
