"""Tests for the mock CRM tools: loose input, logging, argument checks and forced failures."""
import pytest
from langgraph.types import Command

from app import data, tools


@pytest.fixture(autouse=True)
def fresh_log():
    data.reset()
    yield
    data.reset()


def run(tool, args, **configurable):
    """Invoke a tool the way the graph does and return its ToolMessage, from a Command or not."""
    call = {"type": "tool_call", "id": "c1", "name": tool.name, "args": args}
    result = tool.invoke(call, config={"configurable": {"thread_id": "s1", **configurable}})
    return result.update["messages"][0] if isinstance(result, Command) else result


def credit(customer_id="C-1001", amount=49.0, **configurable):
    args = {"customer_id": customer_id, "action": "credit", "amount": amount, "reason": "double charge"}
    return run(tools.apply_action, args, **configurable)


def plan_change(customer_id="C-1005", new_plan="enterprise"):
    """Run apply_action for a plan change, by default moving Eli (Free) to Enterprise."""
    args = {"customer_id": customer_id, "action": "plan_change", "new_plan": new_plan, "reason": "upgrade"}
    return run(tools.apply_action, args)


def test_verify_identity_accepts_email_case_and_spaces():
    message = run(tools.verify_identity, {"email": " AVA@acme.test ", "pin": " 1111 "})
    assert message.artifact["customer_id"] == "C-1001"


def test_verify_identity_ignores_spaces_inside_the_pin():
    message = run(tools.verify_identity, {"email": "ava@acme.test", "pin": "11 11"})
    assert message.artifact["customer_id"] == "C-1001"


def test_verify_identity_rejects_a_wrong_pin():
    message = run(tools.verify_identity, {"email": "ava@acme.test", "pin": "9999"})
    assert message.artifact == {}
    assert "No customer matches" in message.content


def test_get_subscription_shows_the_duplicate_charge():
    message = run(tools.get_subscription, {"customer_id": "C-1001"})
    assert message.content.count("$49.00") >= 2
    assert message.artifact == {"tier": "pro"}


def test_get_subscription_accepts_a_lowercase_id():
    message = run(tools.get_subscription, {"customer_id": "c-1001"})
    assert message.artifact == {"tier": "pro"}


@pytest.mark.parametrize("customer_id", ["c 1001", " C - 1001 ", "C1001"])
def test_get_subscription_accepts_spaces_or_a_missing_hyphen_in_the_id(customer_id):
    message = run(tools.get_subscription, {"customer_id": customer_id})
    assert message.artifact == {"tier": "pro"}


def test_get_subscription_for_an_unknown_customer():
    message = run(tools.get_subscription, {"customer_id": "C-9999"})
    assert "No customer with id C-9999" in message.content
    assert message.artifact == {}


@pytest.mark.parametrize("customer_id, status", [
    ("C-1001", "active"),
    ("C-1003", "expired"),
    ("C-1004", "disputed"),
])
def test_get_contract_status_for_each_customer(customer_id, status):
    message = run(tools.get_contract_status, {"customer_id": customer_id})
    assert message.artifact == {"contract_status": status}
    assert status in message.content


def test_apply_action_credit_returns_a_reference_and_logs_it():
    message = credit()
    assert "CR-1042" in message.content
    assert "$49.00" in message.content
    assert data.session_log("s1")[0]["kind"] == "credit"


def test_apply_action_plan_change_returns_a_reference_and_logs_it():
    args = {"customer_id": "C-1005", "action": "plan_change", "new_plan": "pro", "reason": "upgrade"}
    message = run(tools.apply_action, args)
    assert "PC-3001" in message.content
    assert message.artifact["action"]["kind"] == "plan_change"
    assert data.session_log("s1")[0]["kind"] == "plan_change"


def test_apply_action_for_an_unknown_customer():
    message = credit(customer_id="C-9999")
    assert "No customer with id C-9999" in message.content
    assert message.artifact == {}
    assert data.session_log("s1") == []


def test_credits_show_up_in_the_next_subscription_lookup():
    credit()
    message = run(tools.get_subscription, {"customer_id": "C-1001"})
    assert "CR-1042" in message.content


def test_a_scheduled_plan_change_shows_up_in_the_next_subscription_lookup():
    plan_change()
    message = run(tools.get_subscription, {"customer_id": "C-1005"})
    assert "Scheduled plan change: enterprise from the next billing period, reference PC-3001." in message.content
    assert message.artifact == {"tier": "free"}


def test_the_same_plan_change_twice_is_refused():
    plan_change()
    message = plan_change()
    assert "already scheduled" in message.content
    assert [entry["reference"] for entry in data.session_log("s1")] == ["PC-3001"]


def test_a_different_plan_after_a_scheduled_change_is_allowed():
    plan_change(new_plan="enterprise")
    assert "PC-3002" in plan_change(new_plan="pro").content


def test_each_session_has_its_own_log():
    data.record("s1", "credit", {"customer_id": "C-1001", "amount": 49.0})
    assert data.record("s2", "credit", {"customer_id": "C-1001", "amount": 49.0}) == "CR-1042"
    assert data.record("s1", "credit", {"customer_id": "C-1001", "amount": 49.0}) == "CR-1043"


@pytest.mark.parametrize("amount", [0, -5, None])
def test_apply_action_rejects_a_non_positive_or_missing_amount(amount):
    message = credit(amount=amount)
    assert "amount" in message.content
    assert data.session_log("s1") == []


@pytest.mark.parametrize("new_plan", ["gold", "pro"])
def test_apply_action_rejects_an_unknown_or_unchanged_plan(new_plan):
    args = {"customer_id": "C-1001", "action": "plan_change", "new_plan": new_plan, "reason": "x"}
    message = run(tools.apply_action, args)
    assert "plan" in message.content
    assert data.session_log("s1") == []


@pytest.mark.parametrize("customer_id, new_plan, expected", [
    ("C-1005", "Pro", "Plan changed to pro"),
    ("C-1005", " PRO ", "Plan changed to pro"),
    ("C-1001", "Pro", "already on the pro plan"),
    ("C-1001", " PRO ", "already on the pro plan"),
])
def test_apply_action_reads_the_plan_name_in_any_case(customer_id, new_plan, expected):
    args = {"customer_id": customer_id, "action": "plan_change", "new_plan": new_plan, "reason": "x"}
    assert expected in run(tools.apply_action, args).content
    assert [entry["new_plan"] for entry in data.session_log("s1")] == (["pro"] if customer_id == "C-1005" else [])


def test_escalate_uses_the_plan_sla():
    with_customer = run(tools.escalate_to_human, {"reason": "angry", "customer_id": "C-1002"})
    assert "4 hours" in with_customer.content
    without = run(tools.escalate_to_human, {"reason": "angry"})
    assert "72 hours" in without.content
    assert "T-2051" in with_customer.content


ARGS = {
    "verify_identity": {"email": "ava@acme.test", "pin": "1111"},
    "get_subscription": {"customer_id": "C-1001"},
    "get_contract_status": {"customer_id": "C-1001"},
    "search_policy": {"query": "refunds"},
    "apply_action": {"customer_id": "C-1001", "action": "credit", "amount": 49.0, "reason": "x"},
    "escalate_to_human": {"reason": "x"},
}


@pytest.mark.parametrize("name, fail_tool", [(n, n) for n in ARGS] + [(n, "all") for n in ARGS])
def test_forced_failure_returns_guidance_and_failed(name, fail_tool):
    tool = {t.name: t for t in tools.TOOLS}[name]
    message = run(tool, ARGS[name], fail_tool=fail_tool)
    assert "didn't respond" in message.content
    assert message.artifact["failed"] is True
    assert data.session_log("s1") == []


@pytest.mark.parametrize("tool", tools.TOOLS, ids=lambda t: t.name)
def test_the_model_never_sees_the_injected_config(tool):
    assert "config" not in tool.tool_call_schema.model_json_schema()["properties"]


@pytest.mark.parametrize("customer_id, status", [("C-1003", "expired"), ("C-1004", "disputed")])
def test_get_contract_status_tells_the_model_what_a_non_active_contract_means(customer_id, status):
    message = run(tools.get_contract_status, {"customer_id": customer_id})
    assert f"while the contract is {status}" in message.content
    assert "escalate so a person can review it" in message.content


def test_get_contract_status_adds_no_hold_note_for_an_active_contract():
    message = run(tools.get_contract_status, {"customer_id": "C-1001"})
    assert "needs a person" not in message.content and "need a person" not in message.content


def test_the_action_log_can_live_in_another_store():
    saved = []
    data.use_store(lambda session_id, entry: saved.append((session_id, entry)),
                   lambda session_id: [entry for sid, entry in saved if sid == session_id])
    assert data.record("s1", "ticket", {"customer_id": None, "reason": "x"}) == "T-2051"
    assert data.record("s1", "ticket", {"customer_id": None, "reason": "y"}) == "T-2052"
    assert [sid for sid, _ in saved] == ["s1", "s1"] and data.LOG == {}


def test_fact_tools_write_their_facts_into_the_state():
    call = {"type": "tool_call", "id": "c1", "name": "verify_identity", "args": {"email": "ava@acme.test", "pin": "1111"}}
    update = tools.verify_identity.invoke(call, config={"configurable": {"thread_id": "s1"}}).update
    assert update["customer_id"] == "C-1001" and update["tier"] is None and update["contract_status"] is None
