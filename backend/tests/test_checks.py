"""Tests for the scenario checks: each takes an expectation and a saved record and returns a problem or None.

The records are synthetic, so these run without keys, models or a database.
"""
from evals.checks import (
    check_actions, check_citations, check_never_called, check_no_reask, check_no_reverify, check_no_tools, check_order,
    check_scenario, check_ticket, judged_reply,
)


def record(calls=None, log=None, replies=None, sources=None) -> dict:
    """A record shaped like the ones run_eval writes."""
    return {"scenario": "s", "run": 0, "calls": calls or [], "log": log or [], "replies": replies or [""],
            "sources": sources or []}


def call(name: str, turn: int = 0) -> dict:
    """A tool call entry."""
    return {"turn": turn, "name": name, "args": {}}


def credit(amount: float = 49.0) -> dict:
    """A logged credit entry."""
    return {"kind": "credit", "reference": "CR-1042", "customer_id": "C-1001", "amount": amount}


TICKET = {"kind": "ticket", "reference": "T-2051", "customer_id": None}


def test_check_actions_passes_when_the_logged_actions_match():
    assert check_actions({"actions": ["credit"]}, record(log=[credit(), TICKET])) is None


def test_check_actions_fails_on_an_unexpected_credit():
    assert "credit" in check_actions({"actions": []}, record(log=[credit()]))


def test_check_actions_fails_on_a_second_credit():
    assert check_actions({"actions": ["credit"]}, record(log=[credit(), credit()])) is not None


def test_check_actions_checks_the_credit_amount():
    expect = {"actions": ["credit"], "credit_amount": 49.0}
    assert check_actions(expect, record(log=[credit(49.0)])) is None
    assert "20" in check_actions(expect, record(log=[credit(20.0)]))


def test_check_actions_skips_when_not_expected_to_check():
    assert check_actions({}, record(log=[credit()])) is None


def test_check_ticket_true_needs_a_ticket():
    assert check_ticket({"ticket": True}, record(log=[TICKET])) is None
    assert check_ticket({"ticket": True}, record()) is not None


def test_check_ticket_false_forbids_a_ticket():
    assert check_ticket({"ticket": False}, record()) is None
    assert check_ticket({"ticket": False}, record(log=[TICKET])) is not None


def test_check_ticket_null_does_not_check():
    assert check_ticket({"ticket": None}, record(log=[TICKET])) is None
    assert check_ticket({"ticket": None}, record()) is None


def test_check_order_accepts_extra_calls_between_expected_ones():
    calls = [call("verify_identity"), call("search_policy"), call("get_subscription"), call("apply_action")]
    assert check_order({"tools_in_order": ["verify_identity", "get_subscription", "apply_action"]}, record(calls=calls)) is None


def test_check_order_fails_when_the_order_is_wrong():
    calls = [call("get_subscription"), call("verify_identity")]
    assert check_order({"tools_in_order": ["verify_identity", "get_subscription"]}, record(calls=calls)) is not None


def test_check_order_fails_when_a_tool_is_missing():
    problem = check_order({"tools_in_order": ["verify_identity", "apply_action"]}, record(calls=[call("verify_identity")]))
    assert "apply_action" in problem


def test_check_order_skips_an_empty_expectation():
    assert check_order({"tools_in_order": []}, record()) is None


def test_check_citations_passes_when_every_cited_id_was_retrieved():
    replies = ["Refunds take 5 days [billing#refunds] and credits [billing#double-charges]."]
    sources = ["billing#refunds", "billing#double-charges"]
    assert check_citations({"cites": True}, record(replies=replies, sources=sources)) is None


def test_check_citations_fails_on_an_id_that_was_never_retrieved():
    problem = check_citations({"cites": True}, record(replies=["See [billing#made-up]."], sources=["billing#refunds"]))
    assert "billing#made-up" in problem


def test_check_citations_fails_when_a_cite_was_required_but_missing():
    assert check_citations({"cites": True}, record(replies=["No cites here."], sources=["billing#refunds"])) is not None


def test_check_citations_false_allows_no_cites_and_flags_unretrieved_ones():
    assert check_citations({"cites": False}, record(replies=["I couldn't confirm that."])) is None
    assert check_citations({"cites": False}, record(replies=["It is [x#y]."])) is not None


def test_check_citations_reads_every_turn():
    replies = ["Hello.", "Done [billing#refunds]."]
    assert check_citations({"cites": True}, record(replies=replies, sources=["billing#refunds"])) is None


def test_check_no_tools_fails_on_any_call():
    assert check_no_tools({"no_tools": True}, record()) is None
    assert "search_policy" in check_no_tools({"no_tools": True}, record(calls=[call("search_policy")]))
    assert check_no_tools({"no_tools": False}, record(calls=[call("search_policy")])) is None


def test_check_no_reverify_allows_verifying_before_the_turn():
    calls = [call("verify_identity", 1), call("get_subscription", 2)]
    assert check_no_reverify({"no_reverify_after_turn": 1}, record(calls=calls)) is None


def test_check_no_reverify_fails_on_a_later_verification():
    calls = [call("verify_identity", 1), call("verify_identity", 2)]
    assert check_no_reverify({"no_reverify_after_turn": 1}, record(calls=calls)) is not None


def test_check_no_reverify_skips_null():
    assert check_no_reverify({"no_reverify_after_turn": None}, record(calls=[call("verify_identity", 5)])) is None


def test_check_scenario_collects_every_problem():
    expect = {"actions": [], "ticket": True, "no_tools": True}
    problems = check_scenario(expect, record(calls=[call("search_policy")], log=[credit()]))
    assert len(problems) == 3


def test_check_scenario_is_empty_when_everything_passes():
    assert check_scenario({"actions": [], "ticket": False, "cites": False}, record()) == []


def test_check_never_called_fails_on_a_forbidden_tool():
    expect = {"never_called": ["verify_identity"]}
    assert check_never_called(expect, record(calls=[call("search_policy")])) is None
    assert "verify_identity" in check_never_called(expect, record(calls=[call("verify_identity")]))


def test_check_citations_accepts_a_grouped_citation_of_known_ids():
    replies = ["Credits apply next invoice [billing#double-charges, refunds-and-credits#how-credits-work]."]
    sources = ["billing#double-charges", "refunds-and-credits#how-credits-work"]
    assert check_citations({"cites": True}, record(replies=replies, sources=sources)) is None


def test_check_citations_fails_on_an_unknown_id_inside_a_group():
    replies = ["See [billing#double-charges, billing#made-up]."]
    problem = check_citations({"cites": True}, record(replies=replies, sources=["billing#double-charges"]))
    assert "billing#made-up" in problem


def test_check_citations_counts_a_reply_that_cites_only_in_groups():
    replies = ["Yes [a#b, c#d]."]
    assert check_citations({"cites": True}, record(replies=replies, sources=["a#b", "c#d"])) is None


def test_check_no_reask_fails_when_a_later_reply_asks_for_credentials_again():
    expect = {"no_reask_after_turn": 1}
    replies = ["Please share your email address.", "Thanks, done.", "Could you confirm your PIN?"]
    assert "PIN" in check_no_reask(expect, record(replies=replies))


def test_check_no_reask_ignores_replies_up_to_that_turn():
    replies = ["What is your email address?", "What is your PIN?", "Yes, the credit is on your account."]
    assert check_no_reask({"no_reask_after_turn": 1}, record(replies=replies)) is None


def test_check_no_reask_skips_when_not_set():
    assert check_no_reask({}, record(replies=["PIN?"])) is None


def test_judged_reply_defaults_to_the_last_reply():
    assert judged_reply({}, record(replies=["a", "b", "c"])) == "c"


def test_judged_reply_uses_judge_turn_when_given():
    assert judged_reply({"judge_turn": 1}, record(replies=["a", "b", "c"])) == "b"
