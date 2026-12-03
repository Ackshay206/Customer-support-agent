"""Tests for scoring the retrieval eval: recall, answerable questions blocked, unanswerable ones passed."""
from evals.retrieval_eval import mrr_of, pick_threshold, score_thresholds


def row(row_id: str, recall: float | None, scores: list[float]) -> dict:
    """A row shaped like the ones run() returns; recall None marks an unanswerable question."""
    return {"id": row_id, "expected": [] if recall is None else ["x"], "recall": recall, "rr": recall,
            "hits": [{"id": f"doc#{n}", "score": s} for n, s in enumerate(scores, start=1)]}


def test_recall_averages_over_answerable_questions_only():
    rows = [row("a", 1.0, [0.9]), row("b", 0.0, [0.9]), row("u", None, [0.9])]
    assert score_thresholds(rows, [0.5])[0]["recall_at_k"] == 0.5


def test_mrr_averages_over_answerable_questions_only():
    assert mrr_of([row("a", 1.0, [0.9]), row("b", 0.5, [0.9]), row("u", None, [0.9])]) == 0.75


def test_answerable_blocked_counts_top_scores_below_threshold():
    rows = [row("a", 1.0, [0.7]), row("b", 1.0, [0.5]), row("c", 1.0, [0.4])]
    blocked = [r["answerable_blocked"] for r in score_thresholds(rows, [0.4, 0.6, 0.8])]
    assert blocked == [0, 2, 3]


def test_unanswerable_passed_counts_top_scores_at_or_above_threshold():
    rows = [row("u1", None, [0.6]), row("u2", None, [0.5]), row("u3", None, [])]
    passed = [r["unanswerable_passed"] for r in score_thresholds(rows, [0.5, 0.55, 0.7])]
    assert passed == [2, 1, 0]


def test_pick_blocks_the_most_unanswerable_with_at_most_one_answerable_blocked():
    table = [
        {"threshold": 0.5, "recall_at_k": 1.0, "answerable_blocked": 0, "unanswerable_passed": 6},
        {"threshold": 0.6, "recall_at_k": 1.0, "answerable_blocked": 1, "unanswerable_passed": 3},
        {"threshold": 0.7, "recall_at_k": 1.0, "answerable_blocked": 4, "unanswerable_passed": 0},
    ]
    assert pick_threshold(table)["threshold"] == 0.6
