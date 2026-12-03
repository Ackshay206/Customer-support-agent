"""Turn one customer message into the events the UI draws, and rebuild old turns from the history.

    agent.stream ─┬─ "messages" from the assistant ─► token
                  ├─ "updates" after each node      ─► step, trace, sources, facts, replace
                  └─ "custom" from emit()           ─► trace (llm), step (checks)
    then          ─► check (citations), done (turn totals)
"""
import logging
import re
import time
from collections.abc import Iterator
from threading import Event
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph

from app.agent import FACT_KEYS, finish_stuck_turn, human, repair_dangling_calls, turn_config
from app.config import REVIEW_LABEL, SCREEN_LABEL, TOOL_LABELS
from app.prompts import CANCELLED_NOTE, NOT_RUN_NOTE
from app.util import text_of

log = logging.getLogger(__name__)

# Matches [billing#2] and grouped ones like [billing#2, pro-plan#1].
CITATION = re.compile(r"\[([a-z0-9-]+#[a-z0-9-]+(?:,\s*[a-z0-9-]+#[a-z0-9-]+)*)\]")

INTERNAL_ERROR = "Something went wrong on our side. Your conversation is saved; please try again."


def cited_ids(text: str) -> list[str]:
    """Every passage id the text cites, in order, with groups split apart."""
    return [part.strip() for group in CITATION.findall(text) for part in group.split(",")]


def label_for(call: dict) -> str:
    """The step label for a tool call, e.g. "Checking your plan" or "Applying credit"."""
    action = str(call["args"].get("action", "action")).replace("_", " ")
    return TOOL_LABELS.get(call["name"], call["name"]).format(action=action)


def tool_status(message: ToolMessage) -> str:
    """How a tool result ended: done, failed, refused (by the guard) or not_run."""
    if message.status == "error" or (message.artifact or {}).get("failed"):
        return "failed"
    if message.content in (NOT_RUN_NOTE, CANCELLED_NOTE):
        return "not_run"
    if str(message.content).startswith("Refused"):
        return "refused"
    return "done"


def sources_in(messages: list) -> set[str]:
    """The ids of every passage search_policy has returned in these messages."""
    return {source["id"] for message in messages if isinstance(message, ToolMessage)
            for source in (message.artifact or {}).get("sources", [])}


def new_turn(values: dict) -> dict:
    """The bookkeeping for one turn: the open tool calls, the sources seen, the reply and the totals."""
    # Passages from earlier turns are still in the conversation, so citing them is fair.
    return {"calls": {}, "sources": [], "known": sources_in(values.get("messages", [])), "reply": "",
            "message_id": None, "facts": {key: values.get(key) for key in FACT_KEYS},
            "totals": {"input_tokens": 0, "output_tokens": 0, "cost": 0.0}}


def token_event(chunk, metadata: dict, turn: dict) -> dict | None:
    """A token event for text the assistant node wrote, or None for anything else."""
    if metadata.get("langgraph_node") != "assistant":
        return None
    text = text_of(chunk)
    if not text:
        return None
    # A new message in the same turn starts a new paragraph.
    if chunk.id != turn["message_id"] and turn["reply"]:
        text = "\n\n" + text
    turn["message_id"] = chunk.id
    turn["reply"] += text
    return {"type": "token", "text": text}


def check_step(label: str, detail: str) -> dict:
    """A refused step for a guardrail that stopped a message or a reply."""
    return {"type": "step", "id": f"guard-{uuid4().hex[:8]}", "kind": "guardrail", "label": label,
            "status": "refused", "detail": detail}


def assistant_events(message: AIMessage, turn: dict) -> list[dict]:
    """A running step for each tool call the model asked for, and an error event for the fallback reply."""
    events = []
    for call in message.tool_calls:
        turn["calls"][call["id"]] = {"name": call["name"], "args": call["args"], "started": time.monotonic()}
        events.append({"type": "step", "id": call["id"], "kind": "tool", "label": label_for(call),
                       "status": "running"})
    if message.response_metadata.get("fallback"):
        events.append({"type": "error", "kind": "llm", "message": text_of(message), "recoverable": True})
    return events


def screen_events(message: AIMessage, turn: dict) -> list[dict]:
    """The refused check and the fixed reply, when the screen stopped the message."""
    turn["reply"] = text_of(message)
    return [check_step(SCREEN_LABEL, message.response_metadata["blocked"]), {"type": "token", "text": turn["reply"]}]


def review_events(message: AIMessage, turn: dict) -> list[dict]:
    """The refused check and the replacement text, when the review withheld the reply."""
    turn["reply"] = text_of(message)
    return [check_step(REVIEW_LABEL, message.response_metadata["withheld"]), {"type": "replace", "text": turn["reply"]}]


def result_events(message: ToolMessage, turn: dict) -> list[dict]:
    """The finished step, its tool trace and any sources, for one tool result (or guard reply)."""
    call = turn["calls"].get(message.tool_call_id, {"name": message.name, "args": {}, "started": time.monotonic()})
    ms = int((time.monotonic() - call["started"]) * 1000)
    status = tool_status(message)
    artifact = message.artifact or {}
    events = [
        {"type": "step", "id": message.tool_call_id, "kind": "tool", "status": status, "ms": ms,
         "label": label_for(call), "detail": str(message.content)[:200]},
        {"type": "trace", "kind": "tool", "name": call["name"], "args": call["args"],
         "result": str(message.content), "artifact": artifact, "ms": ms, "status": status},
    ]
    if artifact.get("sources"):
        turn["sources"] += artifact["sources"]
        events.append({"type": "sources", "items": turn["sources"]})
    return events


def tool_events(update: dict | list[dict], turn: dict) -> list[dict]:
    """Result events for each tool message, then a facts event when the tools wrote any facts."""
    # Tools that return a Command arrive as a list of small updates, one key each.
    updates = update if isinstance(update, list) else [update]
    events = [event for part in updates for message in part.get("messages", []) for event in result_events(message, turn)]
    facts = {key: value for part in updates for key, value in part.items() if key in FACT_KEYS}
    if facts:
        turn["facts"] = turn["facts"] | facts
        events.append({"type": "facts", **turn["facts"]})
    return events


def update_events(node: str, update: dict | list | None, turn: dict) -> list[dict]:
    """The events one node's update means for the UI; most nodes may send no update at all."""
    if not update:
        return []
    if node == "assistant":
        return assistant_events(update["messages"][-1], turn)
    if node == "screen":
        return screen_events(update["messages"][-1], turn)
    if node == "review":
        return review_events(update["messages"][-1], turn)
    if node == "guard":
        return [event for message in update["messages"] for event in result_events(message, turn)]
    if node == "tools":
        return tool_events(update, turn)
    return []


def citation_check(turn: dict) -> dict:
    """Whether every passage the reply cites was really returned by search_policy in this conversation."""
    cited = cited_ids(turn["reply"])
    known = turn["known"] | {source["id"] for source in turn["sources"]}
    valid = [passage for passage in cited if passage in known]
    return {"type": "check", "cited": len(cited), "valid": len(valid), "verified": bool(cited) and len(valid) == len(cited)}


def turn_events(
    agent: CompiledStateGraph, session_id: str, text: str, mode: str = "chat",
    debug: dict | None = None, stop: Event | None = None,
) -> Iterator[dict]:
    """The UI events for one customer message, ending with done (or stopping early when stop is set)."""
    config = turn_config(session_id, mode, debug)
    started = time.monotonic()
    try:
        repair_dangling_calls(agent, config)
        turn = new_turn(agent.get_state(config).values)
        stream = agent.stream({"messages": [human(text, mode)]}, config,
                              stream_mode=["updates", "messages", "custom"])
        for kind, chunk in stream:
            if stop is not None and stop.is_set():
                return
            if kind == "messages":
                event = token_event(*chunk, turn)
                events = [event] if event else []
            elif kind == "updates":
                events = [event for node, update in chunk.items() for event in update_events(node, update, turn)]
            else:
                events = [chunk]
                if chunk.get("type") == "trace" and chunk.get("status") == "ok":
                    for key in turn["totals"]:
                        turn["totals"][key] += chunk.get(key, 0)
            yield from events
    except GraphRecursionError:  # the boundary: a runaway loop becomes a ticket, not an error
        apology = finish_stuck_turn(agent, config)
        yield {"type": "token", "text": ("\n\n" if turn["reply"] else "") + apology}
    except Exception:  # the boundary: whatever broke, the customer gets a message and can carry on
        log.exception("turn failed for session %s", session_id)
        yield {"type": "error", "kind": "internal", "message": INTERNAL_ERROR, "recoverable": True}
        return
    # Voice replies name the policy instead of citing ids.
    if mode == "chat" and (turn["sources"] or cited_ids(turn["reply"])):
        yield citation_check(turn)
    yield {"type": "done", "turn": {"ms": int((time.monotonic() - started) * 1000), **turn["totals"]}}


def history(messages: list) -> list[dict]:
    """The conversation as the UI shows it: each customer message, then the reply with its steps and sources."""
    shown = []
    for message in messages:
        if isinstance(message, HumanMessage):
            shown.append({"role": "user", "text": text_of(message), "mode": message.additional_kwargs.get("mode", "chat")})
            shown.append({"role": "assistant", "text": "", "steps": [], "sources": []})
        elif not shown:
            continue
        elif isinstance(message, AIMessage):
            reply = shown[-1]
            text = text_of(message)
            if text:
                reply["text"] += ("\n\n" if reply["text"] else "") + text
            reply["steps"] += [{"id": call["id"], "label": label_for(call), "status": "running"} for call in message.tool_calls]
        elif isinstance(message, ToolMessage):
            reply = shown[-1]
            for step in reply["steps"]:
                if step["id"] == message.tool_call_id:
                    step["status"] = tool_status(message)
            reply["sources"] += (message.artifact or {}).get("sources", [])
    return shown
