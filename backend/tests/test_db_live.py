"""Live tests against the Supabase database in backend/.env. Run with: LIVE=1 pytest -m live"""
import uuid

import pytest

from app import db
from app.agent import ask, build_agent
from tests.fakes import FakeModel, ai

pytestmark = pytest.mark.live


@pytest.fixture(scope="module", autouse=True)
def tables():
    db.setup()
    db.checkpointer()


def test_live_a_new_agent_sees_the_saved_conversation():
    session = f"live-{uuid.uuid4()}"
    first = build_agent([("fake", FakeModel(responses=[ai("Hello!")]))], db.checkpointer())
    ask(first, session, "hi")
    second = build_agent([("fake", FakeModel(responses=[ai("unused")]))], db.checkpointer())
    texts = [message.content for message in second.get_state({"configurable": {"thread_id": session}}).values["messages"]]
    assert texts == ["hi", "Hello!"]


def test_live_traces_round_trip():
    session = f"live-{uuid.uuid4()}"
    db.save_trace(session, 1, {"totals": {"ms": 5}})
    db.save_trace(session, 1, {"totals": {"ms": 7}})
    assert db.load_traces(session) == [{"totals": {"ms": 7}}]


def test_live_every_table_has_row_level_security():
    names = ("policy_chunks", "traces") + db.CHECKPOINT_TABLES
    with db.pool().connection() as connection:
        rows = connection.execute(
            "SELECT tablename, rowsecurity FROM pg_tables WHERE schemaname = 'public' AND tablename = ANY(%s)",
            (list(names),),
        ).fetchall()
    assert dict(rows) == {name: True for name in names}
