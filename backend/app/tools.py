"""The agent's tools: account tools over the mock CRM, and the policy search.

None of them raise. The three that establish facts (who the customer is, their plan, their contract)
return a Command, which adds the result and writes those facts to the state in one step; the others
return (content for the model, artifact for the UI). Plan rules are checked by the guard, not here.
"""
from typing import Annotated, Literal

from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.types import Command

from app import data, rag
from app.config import SYSTEM_NAMES
from app.prompts import (
    CONTRACT_HOLD_NOTE, GAP_NOTE, PARTIAL_NOTE, PASSAGES_HEADER, PLAN_SCHEDULED_NOTE, SEARCH_DOWN_NOTE,
    SERVICE_DOWN_NOTE,
)


def session_of(config: RunnableConfig) -> str:
    """The session id (the graph's thread_id), or "local" when run outside a thread."""
    return config.get("configurable", {}).get("thread_id", "local")


def failing(config: RunnableConfig, name: str) -> bool:
    """True when the debug switch forces this tool (or every tool) to fail."""
    return config.get("configurable", {}).get("fail_tool") in (name, "all")


def service_down(name: str) -> tuple[str, dict]:
    """The guidance and failed artifact returned when a tool is forced to fail."""
    return SERVICE_DOWN_NOTE.format(system=SYSTEM_NAMES[name]), {"failed": True}


def no_customer(customer_id: str) -> tuple[str, dict]:
    """The reply for an id that isn't in the CRM."""
    return f"No customer with id {customer_id}.", {}


def reply(call_id: str, name: str, content: str, artifact: dict | None = None, facts: dict | None = None) -> Command:
    """The tool's result as a ToolMessage, with any facts it established written straight into the state."""
    message = ToolMessage(content=content, artifact=artifact or {}, tool_call_id=call_id, name=name)
    return Command(update={"messages": [message], **(facts or {})})


@tool
def verify_identity(
    email: str, pin: str, config: RunnableConfig, call_id: Annotated[str, InjectedToolCallId]
) -> Command:
    """Check the customer's email and PIN. Call this before any account lookup or change."""
    if failing(config, "verify_identity"):
        return reply(call_id, "verify_identity", *service_down("verify_identity"))
    customer = data.find_customer(email, pin)
    if customer is None:
        return reply(call_id, "verify_identity", "No customer matches that email and PIN. Ask them to check both.")
    # Cleared so a previous customer's plan and contract can't carry over.
    facts = {"customer_id": customer["id"], "tier": None, "contract_status": None}
    return reply(call_id, "verify_identity", f"Verified: {customer['name']}, customer {customer['id']}.", facts, facts)


@tool
def get_subscription(customer_id: str, config: RunnableConfig, call_id: Annotated[str, InjectedToolCallId]) -> Command:
    """Get the customer's plan, seats, monthly price, billing status and last three charges."""
    if failing(config, "get_subscription"):
        return reply(call_id, "get_subscription", *service_down("get_subscription"))
    customer_id = data.normalize_id(customer_id)
    customer = data.CUSTOMERS.get(customer_id)
    if customer is None:
        return reply(call_id, "get_subscription", *no_customer(customer_id))
    lines = [
        f"Plan: {customer['tier']}, {customer['seats']} seats, ${customer['monthly_price']:.2f}/month.",
        f"Billing status: {customer['billing_status']}.",
        "Last three charges:",
    ]
    for charge in customer["charges"][-3:]:
        lines.append(f"- {charge['date']}: ${charge['amount']:.2f} ({charge['description']})")
    session_id = session_of(config)
    for entry in data.actions_for(session_id, "credit", customer_id):
        lines.append(f"Credit applied this session: ${entry['amount']:.2f}, reference {entry['reference']}.")
    for entry in data.actions_for(session_id, "plan_change", customer_id):
        lines.append(f"Scheduled plan change: {entry['new_plan']} from the next billing period, "
                     f"reference {entry['reference']}.")
    facts = {"tier": customer["tier"]}
    return reply(call_id, "get_subscription", "\n".join(lines), facts, facts)


@tool
def get_contract_status(
    customer_id: str, config: RunnableConfig, call_id: Annotated[str, InjectedToolCallId]
) -> Command:
    """Get the customer's contract status, start and end dates, and terms."""
    if failing(config, "get_contract_status"):
        return reply(call_id, "get_contract_status", *service_down("get_contract_status"))
    customer_id = data.normalize_id(customer_id)
    contract = data.CONTRACTS.get(customer_id)
    if contract is None:
        return reply(call_id, "get_contract_status", *no_customer(customer_id))
    content = (f"Contract status: {contract['status']}. "
               f"Started {contract['start']}, ends {contract['end']}. Terms: {contract['terms']}")
    if contract["status"] != "active":
        content += " " + CONTRACT_HOLD_NOTE.format(status=contract["status"])
    facts = {"contract_status": contract["status"]}
    return reply(call_id, "get_contract_status", content, facts, facts)


def policy_reply(found: dict) -> tuple[str, dict]:
    """The content and artifact for a search: the passages, the passages with a caveat, or a note."""
    artifact = {"sources": [], "verdict": found["verdict"], "best": found["best"], "reason": found["reason"]}
    if found["verdict"] == "unavailable":
        return SEARCH_DOWN_NOTE, artifact | {"failed": True}
    if found["verdict"] not in ("answers", "partial"):
        return GAP_NOTE, artifact
    artifact["sources"] = [{key: hit[key] for key in ("id", "doc", "section", "score")} for hit in found["hits"]]
    content = PASSAGES_HEADER + "\n\n" + rag.format_passages(found["hits"])
    if found["verdict"] == "partial":
        content += "\n\n" + PARTIAL_NOTE.format(reason=found["reason"])
    return content, artifact


@tool(response_format="content_and_artifact")
def search_policy(query: str, config: RunnableConfig, tier: str = "all") -> tuple[str, dict]:
    """Search Lumen's policies to answer a question; pass the customer's plan as tier once you know it."""
    if failing(config, "search_policy"):
        return service_down("search_policy")
    tier = tier.strip().lower()
    if tier not in data.PLANS:
        tier = "all"
    return policy_reply(rag.search(query, tier, config))


def scheduled_change(session_id: str, customer_id: str) -> dict | None:
    """The customer's latest plan change this session (the one that takes effect next), or None."""
    changes = data.actions_for(session_id, "plan_change", customer_id)
    return changes[-1] if changes else None


def action_problem(
    customer: dict, action: str, amount: float | None, new_plan: str, scheduled: dict | None
) -> str | None:
    """What is wrong with the action's arguments, or None when they are fine."""
    if action == "credit" and (amount is None or amount <= 0):
        return "A credit needs an amount greater than 0. Ask the customer how much."
    if action == "plan_change" and new_plan not in data.PLANS:
        return f"The new plan must be one of: {', '.join(sorted(data.PLANS))}."
    if action == "plan_change" and new_plan == customer["tier"]:
        return f"The customer is already on the {new_plan} plan. Ask which plan they want instead."
    if action == "plan_change" and scheduled and new_plan == scheduled["new_plan"]:
        return PLAN_SCHEDULED_NOTE.format(plan=new_plan, reference=scheduled["reference"])
    return None


@tool(response_format="content_and_artifact")
def apply_action(
    customer_id: str,
    action: Literal["credit", "plan_change"],
    reason: str,
    config: RunnableConfig,
    amount: float | None = None,
    new_plan: str | None = None,
) -> tuple[str, dict]:
    """Apply a credit (needs amount) or a plan change (needs new_plan) to the customer's account."""
    if failing(config, "apply_action"):
        return service_down("apply_action")
    customer_id = data.normalize_id(customer_id)
    new_plan = (new_plan or "").strip().lower()
    customer = data.CUSTOMERS.get(customer_id)
    if customer is None:
        return no_customer(customer_id)
    scheduled = scheduled_change(session_of(config), customer_id)
    problem = action_problem(customer, action, amount, new_plan, scheduled)
    if problem:
        return problem, {}
    details = {"customer_id": customer_id, "reason": reason}
    if action == "credit":
        details["amount"] = amount
        reference = data.record(session_of(config), "credit", details)
        content = f"Credit of ${amount:.2f} applied, reference {reference}. It will appear on the next invoice."
    else:
        details.update(from_plan=customer["tier"], new_plan=new_plan)
        reference = data.record(session_of(config), "plan_change", details)
        content = f"Plan changed to {new_plan}, reference {reference}. It takes effect on the next invoice."
    return content, {"action": {"kind": action, "reference": reference, **details}}


@tool(response_format="content_and_artifact")
def escalate_to_human(
    reason: str, config: RunnableConfig, customer_id: str | None = None
) -> tuple[str, dict]:
    """Open a ticket so a person follows up. Always available, even for unverified customers."""
    if failing(config, "escalate_to_human"):
        return service_down("escalate_to_human")
    customer = data.CUSTOMERS.get(data.normalize_id(customer_id)) if customer_id else None
    hours = data.SLA_HOURS[customer["tier"]] if customer else data.DEFAULT_SLA_HOURS
    details = {"customer_id": customer["id"] if customer else None, "reason": reason}
    reference = data.record(session_of(config), "ticket", details)
    content = f"Ticket {reference} opened. A person will reply within {hours} hours."
    return content, {"ticket": {"reference": reference, "sla_hours": hours, **details}}


TOOLS = [verify_identity, get_subscription, get_contract_status, search_policy, apply_action, escalate_to_human]
