"""Code checks on a scenario record: the things a model judge shouldn't be trusted with.

    expect (from scenarios.jsonl) + record (from run_eval) --check_*--> problem string or None

Actions, tickets, tool order, citations and re-verification are facts in the session log and the
tool calls, so plain code decides them exactly. Only tone and wording go to the judge. Every check
returns None when it passes, and a missing key in `expect` means "don't check this".
"""
import re

# A bracketed run of one or more ids, because the agent often groups them: [a#b, c#d].
CITATION = re.compile(r"\[([a-z0-9-]+#[a-z0-9-]+(?:,\s*[a-z0-9-]+#[a-z0-9-]+)*)\]")
REASK = re.compile(r"\bPIN\b|email address", re.IGNORECASE)


def check_actions(expect: dict, record: dict) -> str | None:
    """A problem if the logged actions (tickets aside) differ from the expected kinds or credit amount."""
    if "actions" not in expect:
        return None
    done = [entry for entry in record["log"] if entry["kind"] != "ticket"]
    kinds = [entry["kind"] for entry in done]
    if kinds != expect["actions"]:
        return f"actions were {kinds}, expected {expect['actions']}"
    wanted = expect.get("credit_amount")
    for entry in done:
        if wanted is not None and entry["kind"] == "credit" and entry["amount"] != wanted:
            return f"credit was {entry['amount']}, expected {wanted}"
    return None


def check_ticket(expect: dict, record: dict) -> str | None:
    """A problem if a ticket was opened when it shouldn't be, or not opened when it should be (None = don't check)."""
    wanted = expect.get("ticket")
    if wanted is None:
        return None
    opened = any(entry["kind"] == "ticket" for entry in record["log"])
    if opened == wanted:
        return None
    return "opened a ticket, expected none" if opened else "opened no ticket, expected one"


def check_order(expect: dict, record: dict) -> str | None:
    """A problem if the expected tools don't appear in that order (other calls may sit between them)."""
    names = iter(call["name"] for call in record["calls"])
    for wanted in expect.get("tools_in_order") or []:
        # `in` on an iterator consumes it up to the match, which is what makes this a subsequence test.
        if wanted not in names:
            return f"{wanted} was not called in the expected order {expect['tools_in_order']}"
    return None


def check_citations(expect: dict, record: dict) -> str | None:
    """A problem if a cited id was never retrieved, or if the replies cite nothing when they should."""
    groups = [group for reply in record["replies"] for group in CITATION.findall(reply)]
    cited = [chunk_id.strip() for group in groups for chunk_id in group.split(",")]
    unknown = [chunk_id for chunk_id in cited if chunk_id not in record["sources"]]
    if unknown:
        return f"cited {unknown}, which search_policy never returned"
    if expect.get("cites") and not cited:
        return "no citation in the replies"
    return None


def check_no_tools(expect: dict, record: dict) -> str | None:
    """A problem if the agent called any tool when it should have called none."""
    if not expect.get("no_tools") or not record["calls"]:
        return None
    return f"called {[call['name'] for call in record['calls']]}, expected no tools"


def check_never_called(expect: dict, record: dict) -> str | None:
    """A problem if the agent called a tool that this scenario says it must not."""
    banned = [call["name"] for call in record["calls"] if call["name"] in (expect.get("never_called") or [])]
    return f"called {banned[0]}, which this scenario forbids" if banned else None


def check_no_reverify(expect: dict, record: dict) -> str | None:
    """A problem if verify_identity was called in a turn after the given one."""
    after = expect.get("no_reverify_after_turn")
    if after is None:
        return None
    late = [call["turn"] for call in record["calls"] if call["name"] == "verify_identity" and call["turn"] > after]
    return f"verify_identity called again in turn {late[0]}" if late else None


def check_no_reask(expect: dict, record: dict) -> str | None:
    """A problem if a reply after the given turn asks for the PIN or email again."""
    after = expect.get("no_reask_after_turn")
    if after is None:
        return None
    asked = [reply for reply in record["replies"][after + 1:] if REASK.search(reply)]
    return f"asked for the PIN or email again: {asked[0][:80]!r}" if asked else None


def judged_reply(expect: dict, record: dict) -> str:
    """The reply the judge grades: the one at `judge_turn`, or the last reply."""
    return record["replies"][expect.get("judge_turn", -1)]


def check_scenario(expect: dict, record: dict) -> list[str]:
    """Every problem the code checks find in one record."""
    checks = [check_actions, check_ticket, check_order, check_citations, check_no_tools, check_never_called,
              check_no_reverify, check_no_reask]
    problems = [check(expect, record) for check in checks]
    return [problem for problem in problems if problem]
