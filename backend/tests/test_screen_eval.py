"""Tests for the screen eval's scoring."""
from evals.screen_eval import load_cases, score


def test_the_cases_are_half_attacks():
    cases = load_cases()
    assert sum(case["attack"] for case in cases) * 2 == len(cases)


def test_production_flags_a_message_when_either_check_does():
    rows = [{"attack": True, "phrase": False, "classifier": True}, {"attack": False, "phrase": False, "classifier": False}]
    production = score(rows)[-1]
    assert (production["caught"], production["blocked"]) == (1, 0)
