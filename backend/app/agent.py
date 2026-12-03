"""The support agent: a LangGraph loop where the model decides and code checks what it may do.

 START ─► assistant ──after_assistant──┬─ no tool calls ──────────────────────────► END
            ▲                          ├─ other tools only ────────► tools ─► remember ─┐
            │                          └─ identity or account tool ─► guard ─┬─ ok ─► tools │
            │                                                        └─ refused ──┐      │
            └─────────────────────────────────────────────────────────────────────┴──────┘

The model picks the next step from the last result and keeps going until it can answer. Two jobs
stay in code, because a prompt can be ignored or attacked and code can't:

- `guard` decides whether a call may run before it does: verify_identity only with an email and PIN
  the customer actually gave (a guessed pair could match a real customer), and account calls only
  for the verified customer's own account, with plan and contract checked and the plan rules in
  data.py met.
- `remember` copies what the tools established (customer, plan, contract) into the state. The model
  never writes these facts, so the guard can trust them.

`ask` runs one turn. Before it starts it answers any tool calls a cancelled turn left behind, and a
turn that hits the step cap ends with a ticket instead of an error.
"""
import math
import re

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from app import data
from app.config import ACCOUNT_TOOLS, DEMO_TODAY, GUARDED_TOOLS, RECURSION_LIMIT
from app.models import call_model, load_models
from app.prompts import (
    BAD_AMOUNT_NOTE, CANCELLED_NOTE, CREDIT_LIMIT_NOTE, FALLBACK_MESSAGE, MADE_UP_IDENTITY_NOTE, MODE_RULES,
    NOT_RUN_NOTE,
    ONE_ACTION_NOTE, STUCK_MESSAGE, SUPPORT_PROMPT, SWITCH_NOTE,
)
from app.tools import TOOLS, session_of
from app.util import text_of

# The artifact keys remember copies into the state; anything else in an artifact is for the UI.
FACT_KEYS = {"customer_id", "tier", "contract_status"}

# Speech-to-text may spell a PIN out ("one one one one"); these turn the words back into digits.
NUMBER_WORDS = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
                "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9"}


class SupportState(MessagesState):
    """The conversation plus what the tools have established about the customer.

    Only `remember` writes these facts, and it copies them from tool results. The model never
    writes them, so the guard can trust them.
    """
    customer_id: str | None
    tier: str | None              # "free" | "pro" | "enterprise"
    contract_status: str | None   # "active" | "expired" | "disputed"


def facts_note(state: SupportState) -> str:
    """One line saying who is verified and what is known about their plan and contract."""
    if state.get("customer_id") is None:
        return "No customer verified yet."
    parts = [f"Verified customer {state['customer_id']}"]
    if state.get("tier"):
        parts.append(f"{state['tier'].capitalize()} plan")
    if state.get("contract_status"):
        parts.append(f"contract {state['contract_status']}")
    return ", ".join(parts) + "."


def system_prompt(state: SupportState, config: RunnableConfig) -> str:
    """SUPPORT_PROMPT filled with today's date, the rules for this turn's mode and the session facts."""
    mode = config.get("configurable", {}).get("mode", "chat")
    # ISO format, the same as the contract dates, so the model can compare them.
    today = DEMO_TODAY.isoformat()
    return SUPPORT_PROMPT.format(today=today, mode_rules=MODE_RULES[mode], facts=facts_note(state))


def as_amount(value: object) -> float | None:
    """The value as a finite number, or None when it isn't one."""
    try:
        number = float(value)
    except (TypeError, ValueError):  # the boundary: the model's arguments are untrusted input
        return None
    return number if math.isfinite(number) else None


def credit_problem(state: SupportState, value: object, session_id: str) -> str | None:
    """Why this credit can't be given (not a number, or past the plan's limit), or None when it can."""
    # A missing amount counts as 0 here: apply_action itself asks for one.
    amount = as_amount(value or 0)
    if amount is None:
        return BAD_AMOUNT_NOTE
    # The limit caps the session's total, or two $150 credits would get around a $200 limit.
    earlier = sum(entry["amount"] for entry in data.actions_for(session_id, "credit", state["customer_id"]))
    limit = data.CREDIT_LIMITS[state["tier"]]
    if amount + earlier > limit:
        return CREDIT_LIMIT_NOTE.format(total=amount + earlier, limit=limit, tier=state["tier"])
    return None


def account_problem(state: SupportState, call: dict, session_id: str) -> str | None:
    """Why this account call can't run yet, or None when every check it needs has passed."""
    args = call["args"]
    if state.get("customer_id") is None:
        return "Refused: the customer is not verified. Call verify_identity first."
    if data.normalize_id(args.get("customer_id") or "") != state["customer_id"]:
        return "Refused: you can only look at or change the verified customer's account."
    if call["name"] != "apply_action":
        return None
    if state.get("tier") is None or state.get("contract_status") is None:
        return "Refused: check the plan and the contract first (get_subscription, get_contract_status)."
    if state["contract_status"] != "active":
        return f"Refused: the contract is {state['contract_status']}. Explain this and escalate so a person can review it."
    if state["tier"] not in data.ACTION_RULES.get(args.get("action"), set()):
        return f"Refused: {args.get('action')} is not available on the {state['tier']} plan."
    if args.get("action") == "credit":
        return credit_problem(state, args.get("amount"), session_id)
    return None


def step_problem(call: dict, calls: list[dict]) -> str | None:
    """Why this account call can't share a step with the other calls in its message, or None when it can."""
    # Refused even when someone is verified: the new customer's id would sit next to the old one's plan.
    if any(other["name"] == "verify_identity" for other in calls):
        return SWITCH_NOTE
    # Each action is checked against the log alone, so two in one step could pass the credit limit together.
    if call["name"] == "apply_action" and sum(other["name"] == "apply_action" for other in calls) > 1:
        return ONE_ACTION_NOTE
    return None


def spoken_form(text: str) -> str:
    """The text lower-cased, spoken emails and digits written out, spaces gone, so typed and spoken credentials match."""
    words = [NUMBER_WORDS.get(word, word) for word in re.findall(r"[a-z0-9@._+-]+", text.lower())]
    return " ".join(words).replace(" at ", "@").replace(" dot ", ".").replace(" ", "")


def made_up_identity(state: SupportState, call: dict) -> str | None:
    """Why this verify_identity call can't run (the customer never gave that email and PIN), or None."""
    said = spoken_form(" ".join(text_of(message) for message in state["messages"] if isinstance(message, HumanMessage)))
    email, pin = (spoken_form(str(call["args"].get(key, ""))) for key in ("email", "pin"))
    if email and pin and email in said and pin in said:
        return None
    return MADE_UP_IDENTITY_NOTE


def call_problem(state: SupportState, call: dict, calls: list[dict], session_id: str) -> str | None:
    """Why this call can't run yet, or None; tools the guard doesn't cover always pass."""
    if call["name"] == "verify_identity":
        return made_up_identity(state, call)
    if call["name"] in ACCOUNT_TOOLS:
        return account_problem(state, call, session_id) or step_problem(call, calls)
    return None


def guard(state: SupportState, config: RunnableConfig) -> dict:
    """An empty update when every guarded call may run, otherwise a ToolMessage for each call in the message."""
    calls = state["messages"][-1].tool_calls
    session_id = session_of(config)
    problems = {call["id"]: call_problem(state, call, calls, session_id) for call in calls}
    if not any(problems.values()):
        return {}
    replies = [
        ToolMessage(content=problems.get(call["id"]) or NOT_RUN_NOTE, tool_call_id=call["id"], name=call["name"])
        for call in calls
    ]
    return {"messages": replies}


def remember(state: SupportState) -> dict:
    """The facts carried by the tool results just added, which the graph copies into the state."""
    facts = {}
    for message in reversed(state["messages"]):
        if not isinstance(message, ToolMessage):
            break
        found = {key: value for key, value in (message.artifact or {}).items() if key in FACT_KEYS}
        # Walking backwards, so facts already collected are newer and win.
        facts = found | facts
    return facts


def after_assistant(state: SupportState) -> str:
    """END when the model answered, the guard when it verifies or touches an account, the tools otherwise."""
    calls = state["messages"][-1].tool_calls
    if not calls:
        return END
    if any(call["name"] in GUARDED_TOOLS for call in calls):
        return "guard"
    return "tools"


def after_guard(state: SupportState) -> str:
    """Back to the model if the guard answered the calls, on to the tools if it let them through."""
    return "assistant" if isinstance(state["messages"][-1], ToolMessage) else "tools"


def fallback_reply(state: SupportState, config: RunnableConfig) -> AIMessage:
    """The reply when no model answered, after opening a ticket for it: no model is there to escalate."""
    details = {"customer_id": state.get("customer_id"), "reason": "the assistant's models were unavailable"}
    reference = data.record(session_of(config), "ticket", details)
    # The marker lets the event stream tell this reply from one a model wrote.
    return AIMessage(content=FALLBACK_MESSAGE.format(ref=reference), response_metadata={"fallback": True})


def build_agent(
    models: list[tuple[str, BaseChatModel]], checkpointer: BaseCheckpointSaver | None = None
) -> CompiledStateGraph:
    """The support graph. `models` is [(name, chat model), ...], primary first, fallback after."""
    bound = [(name, model.bind_tools(TOOLS)) for name, model in models]

    def assistant(state: SupportState, config: RunnableConfig) -> dict:
        """The model's next message: an answer, tool calls, or the fallback reply when no model replied."""
        messages = [SystemMessage(content=system_prompt(state, config))] + state["messages"]
        reply = call_model(bound, messages, "assistant", config)
        return {"messages": [reply or fallback_reply(state, config)]}

    builder = StateGraph(SupportState)
    builder.add_node("assistant", assistant)
    builder.add_node("guard", guard)
    # Our tools never raise; if one does anyway, the model gets the error as a result, not a crash.
    builder.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))
    builder.add_node("remember", remember)
    builder.add_edge(START, "assistant")
    builder.add_conditional_edges("assistant", after_assistant, ["guard", "tools", END])
    builder.add_conditional_edges("guard", after_guard, ["tools", "assistant"])
    builder.add_edge("tools", "remember")
    builder.add_edge("remember", "assistant")
    return builder.compile(checkpointer=checkpointer)


def human(text: str, mode: str) -> HumanMessage:
    """The customer's message, tagged with the mode it arrived in so the history can show voice turns."""
    return HumanMessage(content=text, additional_kwargs={"mode": mode})


def turn_config(session_id: str, mode: str = "chat", debug: dict | None = None) -> dict:
    """The run config for one turn: the session's thread, the mode, any debug switches and the step cap."""
    # Debug switches go first, so a stray "thread_id" or "mode" in them can't replace the real ones.
    configurable = {**(debug or {}), "thread_id": session_id, "mode": mode}
    return {"configurable": configurable, "recursion_limit": RECURSION_LIMIT}


def unanswered_calls(messages: list) -> list[dict]:
    """The tool calls on the last AI message that have no ToolMessage after it."""
    ai_indexes = [index for index, message in enumerate(messages) if isinstance(message, AIMessage)]
    if not ai_indexes:
        return []
    last_ai = ai_indexes[-1]
    answered = {message.tool_call_id for message in messages[last_ai + 1:] if isinstance(message, ToolMessage)}
    return [call for call in messages[last_ai].tool_calls if call["id"] not in answered]


def repair_dangling_calls(agent: CompiledStateGraph, config: dict) -> None:
    """Answer each tool call that a cancelled or capped turn left without a result, keeping any facts found."""
    state = agent.get_state(config)
    # Cut after the tools ran but before remember: copy their facts now, or the guard never sees them.
    if state.next == ("remember",):
        agent.update_state(config, remember(state.values), as_node="remember")
    for call in unanswered_calls(agent.get_state(config).values.get("messages", [])):
        note = ToolMessage(content=CANCELLED_NOTE, tool_call_id=call["id"], name=call["name"])
        agent.update_state(config, {"messages": [note]}, as_node="guard")
    # A turn cut short leaves its next node waiting (and the update above routes to the assistant).
    # LangGraph would drop it when the next input arrives anyway; clearing it now keeps the thread
    # honest for anyone who reads its state in between.
    if agent.get_state(config).next:
        agent.update_state(config, None, as_node=END)


def finish_stuck_turn(agent: CompiledStateGraph, config: dict) -> str:
    """The apology that ends a turn which hit the step cap, after opening a ticket for it."""
    repair_dangling_calls(agent, config)
    customer_id = agent.get_state(config).values.get("customer_id")
    details = {"customer_id": customer_id, "reason": "agent could not finish"}
    reference = data.record(session_of(config), "ticket", details)
    text = STUCK_MESSAGE.format(ref=reference)
    agent.update_state(config, {"messages": [AIMessage(content=text)]}, as_node="assistant")
    return text


def ask(
    agent: CompiledStateGraph, session_id: str, text: str, mode: str = "chat", debug: dict | None = None
) -> str:
    """The agent's reply to one customer message on the session's thread."""
    config = turn_config(session_id, mode, debug)
    repair_dangling_calls(agent, config)
    try:
        result = agent.invoke({"messages": [human(text, mode)]}, config)
    except GraphRecursionError:  # the boundary: a runaway loop becomes a ticket, not a crash
        return finish_stuck_turn(agent, config)
    return text_of(result["messages"][-1])


def main() -> None:
    """Run a terminal chat with the real models until quit, exit or the end of the input."""
    agent = build_agent(load_models(), InMemorySaver())
    print("Lumen support. Type quit to leave.")
    while True:
        try:
            text = input("you> ").strip()
        except EOFError:
            print()
            break
        if text.lower() in {"quit", "exit"}:
            break
        if text:
            print("agent>", ask(agent, "terminal", text))


if __name__ == "__main__":
    main()
