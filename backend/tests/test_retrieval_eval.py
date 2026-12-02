"""Tests for scoring the retrieval eval: recall, answerable questions blocked, unanswerable ones passed.

The rows are synthetic, so these run without keys or a database.
"""
from evals.retrieval_eval import pick_threshold, score_thresholds


def row(row_id: str, expected: list[str], scored: list[tuple[str, float]]) -> dict:
    """A row shaped like the ones run() returns."""
    return {"id": row_id, "expected": expected, "hits": [{"id": i, "score": s} for i, s in scored]}


def test_recall_counts_expected_ids_in_the_top_k():
    rows = [
        row("a", ["x", "y"], [("x", 0.9), ("z", 0.8), ("y", 0.7)]),
        row("b", ["p"], [("q", 0.9), ("r", 0.8)]),
        row("u", [], [("x", 0.9)]),  # unanswerable rows don't count towards recall
    ]
    assert score_thresholds(rows, [0.5])[0]["recall_at_k"] == 0.5  # (2/2 + 0/1) / 2


def test_answerable_blocked_counts_top_scores_below_threshold():
    rows = [row("a", ["x"], [("x", 0.7)]), row("b", ["y"], [("y", 0.5)]), row("c", ["z"], [("z", 0.4)])]
    blocked = [r["answerable_blocked"] for r in score_thresholds(rows, [0.4, 0.6, 0.8])]
    assert blocked == [0, 2, 3]


def test_unanswerable_passed_counts_top_scores_at_or_above_threshold():
    rows = [row("u1", [], [("x", 0.6)]), row("u2", [], [("x", 0.5)]), row("u3", [], [])]
    passed = [r["unanswerable_passed"] for r in score_thresholds(rows, [0.5, 0.55, 0.7])]
    assert passed == [2, 1, 0]


def test_pick_blocks_the_most_unanswerable_with_at_most_one_answerable_blocked():
    table = [
        {"threshold": 0.5, "recall_at_k": 1.0, "answerable_blocked": 0, "unanswerable_passed": 6},
        {"threshold": 0.6, "recall_at_k": 1.0, "answerable_blocked": 1, "unanswerable_passed": 3},
        {"threshold": 0.7, "recall_at_k": 1.0, "answerable_blocked": 4, "unanswerable_passed": 0},
    ]
    assert pick_threshold(table)["threshold"] == 0.6
