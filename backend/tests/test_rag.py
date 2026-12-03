"""Tests for policy search: the score threshold, each grader verdict, the tier filter and failures."""
import os

import pytest
from psycopg_pool import PoolTimeout

from app import db, rag, tools
from app.prompts import GAP_NOTE, PARTIAL_NOTE, SEARCH_DOWN_NOTE
from tests.fakes import FakeModel, ai

# Relative to the threshold, so these tests keep passing when the retrieval eval moves it.
GOOD = rag.MIN_SCORE + 0.05
WEAK = rag.MIN_SCORE - 0.05


def hit(chunk_id: str, section: str, score: float) -> dict:
    """A row shaped like the ones db.search_chunks returns."""
    doc = chunk_id.split("#")[0]
    return {"id": chunk_id, "doc": doc, "section": section, "tier": "all", "text": f"Text of {chunk_id}.",
            "score": score}


HITS = [
    hit("billing#double-charges", "Double charges", GOOD + 0.1),
    hit("refunds-and-credits#duplicate-charges", "Duplicate charges", GOOD),
]


def refuse_to_grade(*args, **kwargs):
    """A grader stand-in that fails the test if the search reaches it."""
    raise AssertionError("the grader must not run")


def fake_search(monkeypatch, hits: list[dict], graded: rag.Grade | None = None) -> list[str]:
    """Replace the embedding, the database and the grader; returns the tiers the database was asked for."""
    tiers = []

    def search_chunks(embedding, tier, k):
        tiers.append(tier)
        return hits

    monkeypatch.setattr(rag, "embed_query", lambda text: [0.1, 0.2])
    monkeypatch.setattr(db, "search_chunks", search_chunks)
    monkeypatch.setattr(rag, "grade", lambda query, passages, config=None: graded)
    return tiers


def search(query: str = "I was charged twice", tier: str = "pro", **configurable):
    """Invoke search_policy the way the graph does and return its ToolMessage."""
    call = {"type": "tool_call", "id": "c1", "name": "search_policy", "args": {"query": query, "tier": tier}}
    return tools.search_policy.invoke(call, config={"configurable": {"thread_id": "s1", **configurable}})


def test_below_min_score_returns_gap_without_grading(monkeypatch):
    fake_search(monkeypatch, [hit("billing#double-charges", "Double charges", WEAK)])
    monkeypatch.setattr(rag, "grade", refuse_to_grade)
    message = search()
    assert message.content.startswith(GAP_NOTE)
    assert message.artifact["verdict"] == "below_threshold"
    assert message.artifact["best"] == WEAK
    assert message.artifact["sources"] == []


def test_no_hits_returns_gap(monkeypatch):
    fake_search(monkeypatch, [])
    monkeypatch.setattr(rag, "grade", refuse_to_grade)
    message = search()
    assert message.content.startswith(GAP_NOTE)
    assert message.artifact["verdict"] == "below_threshold"
    assert message.artifact["best"] is None


def test_grader_none_returns_gap(monkeypatch):
    fake_search(monkeypatch, HITS, rag.Grade(verdict="none", reason="about refunds, not the question"))
    message = search()
    assert message.content.startswith(GAP_NOTE)
    assert message.artifact["verdict"] == "none"
    assert message.artifact["reason"] == "about refunds, not the question"
    assert message.artifact["sources"] == []


def test_grader_partial_adds_the_partial_note(monkeypatch):
    reason = "covers the refund but not when it arrives"
    fake_search(monkeypatch, HITS, rag.Grade(verdict="partial", reason=reason))
    message = search()
    assert "[billing#double-charges]" in message.content
    assert message.content.endswith(PARTIAL_NOTE.format(reason=reason))
    assert message.artifact["verdict"] == "partial"


def test_grader_answers_returns_passages_with_ids(monkeypatch):
    fake_search(monkeypatch, HITS, rag.Grade(verdict="answers", reason="says how double charges are refunded"))
    message = search()
    assert "[billing#double-charges] " in message.content
    assert "Text of refunds-and-credits#duplicate-charges." in message.content
    assert message.artifact["sources"] == [
        {"id": "billing#double-charges", "doc": "billing", "section": "Double charges", "score": GOOD + 0.1},
        {"id": "refunds-and-credits#duplicate-charges", "doc": "refunds-and-credits",
         "section": "Duplicate charges", "score": GOOD},
    ]
    assert message.artifact["verdict"] == "answers"
    assert message.artifact["best"] == GOOD + 0.1
    assert "failed" not in message.artifact


def test_embedding_failure_returns_search_down_and_failed(monkeypatch):
    fake_search(monkeypatch, HITS)

    def broken_embedding(text):
        raise RuntimeError("503 Gemini unavailable")

    monkeypatch.setattr(rag, "embed_query", broken_embedding)
    monkeypatch.setattr(rag, "grade", refuse_to_grade)
    message = search()
    assert message.content == SEARCH_DOWN_NOTE
    assert message.artifact["failed"] is True
    assert message.artifact["verdict"] == "unavailable"


def test_database_failure_returns_search_down_and_failed(monkeypatch):
    fake_search(monkeypatch, HITS)

    def broken_database(embedding, tier, k):
        raise ConnectionError("database unreachable")

    monkeypatch.setattr(db, "search_chunks", broken_database)
    message = search()
    assert message.content == SEARCH_DOWN_NOTE
    assert message.artifact["failed"] is True


def test_grader_unavailable_returns_search_down(monkeypatch):
    fake_search(monkeypatch, HITS, graded=None)
    message = search()
    assert message.content == SEARCH_DOWN_NOTE
    assert message.artifact["failed"] is True
    assert message.artifact["verdict"] == "unavailable"


def test_unknown_tier_searches_all(monkeypatch):
    tiers = fake_search(monkeypatch, HITS, rag.Grade(verdict="answers", reason="ok"))
    search(tier="gold")
    assert tiers == ["all"]


def test_plan_names_match_in_any_case(monkeypatch):
    tiers = fake_search(monkeypatch, HITS, rag.Grade(verdict="answers", reason="ok"))
    search(tier=" Pro ")
    assert tiers == ["pro"]


def test_grading_shows_a_check_step_with_the_verdict(monkeypatch):
    fake_search(monkeypatch, HITS, rag.Grade(verdict="partial", reason="half"))
    events = []
    monkeypatch.setattr(rag, "emit", events.append)
    search()
    running, done = events
    assert running["id"] == done["id"] and running["id"].startswith("grade-")
    assert running["type"] == done["type"] == "step"
    assert running["kind"] == done["kind"] == "check"
    assert running["label"] == done["label"] == "Checking the passages answer the question"
    assert (running["status"], done["status"], done["detail"]) == ("running", "done", "partial")


def test_grade_reads_the_structured_verdict(monkeypatch):
    reply = ai(calls=[("Grade", {"verdict": "partial", "reason": "only the first half"})])
    monkeypatch.setattr(rag, "load_models", lambda: [("fake", FakeModel(responses=[reply]))])
    assert rag.grade("charged twice", HITS) == rag.Grade(verdict="partial", reason="only the first half")


def test_grade_counts_a_reply_that_does_not_parse_as_unavailable(monkeypatch):
    reply = ai(calls=[("Grade", {"verdict": "maybe", "reason": "unsure"})])
    monkeypatch.setattr(rag, "load_models", lambda: [("fake", FakeModel(responses=[reply]))])
    assert rag.grade("charged twice", HITS) is None


@pytest.fixture
def unreachable_database(monkeypatch):
    """Make the database unreachable; yields every pool that db.pool() created."""
    pools = []

    class UnreachablePool:
        """A ConnectionPool whose wait() times out, recording whether it was closed."""


        def __init__(self, conninfo, **kwargs):
            self.closed = False
            pools.append(self)

        def wait(self, timeout):
            raise PoolTimeout(f"couldn't get a connection after {timeout} sec")

        def close(self):
            self.closed = True

    monkeypatch.setenv("DATABASE_URL", "postgresql://db.unreachable.test/postgres")
    monkeypatch.setattr(db, "ConnectionPool", UnreachablePool)
    db.pool.cache_clear()
    yield pools
    db.pool.cache_clear()


def test_a_pool_that_cannot_connect_is_closed_before_the_error_is_raised(unreachable_database):
    with pytest.raises(PoolTimeout):
        db.pool()
    assert [pool.closed for pool in unreachable_database] == [True]


def test_search_with_the_database_down_is_unavailable_and_leaves_no_pool_open(unreachable_database, monkeypatch):
    monkeypatch.setattr(rag, "embed_query", lambda text: [0.1, 0.2])
    monkeypatch.setattr(rag, "grade", refuse_to_grade)
    for _ in range(2):
        assert rag.search("charged twice", "pro")["verdict"] == "unavailable"
    assert [pool.closed for pool in unreachable_database] == [True, True]


def test_vector_literal_formats_floats():
    assert db.vector_literal([0.1, -0.25, 3.0]) == "[0.1,-0.25,3.0]"


@pytest.mark.live
@pytest.mark.skipif(not os.getenv("LIVE"), reason="calls Gemini and Supabase; run with LIVE=1")
def test_live_search_finds_duplicate_charges():
    found = rag.search("charged twice this month", "pro")
    assert found["verdict"] in ("answers", "partial"), found["reason"]
    assert found["hits"][0]["id"] in {"refunds-and-credits#duplicate-charges", "billing#double-charges"}


def test_only_connections_idle_past_the_limit_are_tested(monkeypatch):
    tested = []
    monkeypatch.setattr(db.ConnectionPool, "check_connection", staticmethod(tested.append))
    fresh, idle = object(), object()
    db.note_returned(fresh)
    db.RETURNED[id(idle)] = db.time.monotonic() - db.config.IDLE_CHECK_SECONDS - 1
    db.check_if_idle(fresh)
    db.check_if_idle(idle)
    assert tested == [idle]
