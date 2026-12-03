"""Postgres (Supabase): policy chunks, conversation memory, traces and the CRM action log.

One pool serves the whole app and opens on first use, so modules import without a database. Every
table gets row-level security, so Supabase's public API can't read it; our owner login still can.
"""
import os
import time
from functools import cache

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from app import config

# When each pooled connection was last handed back, keyed by id().
RETURNED: dict[int, float] = {}

CHECKPOINT_TABLES = ("checkpoints", "checkpoint_blobs", "checkpoint_writes", "checkpoint_migrations")

CREATE_TRACES = """
    CREATE TABLE IF NOT EXISTS traces (
        session_id TEXT,
        turn       INT,
        data       JSONB,
        created_at TIMESTAMPTZ DEFAULT now(),
        PRIMARY KEY (session_id, turn)
    )
"""

SAVE_TRACE = """
    INSERT INTO traces (session_id, turn, data) VALUES (%s, %s, %s)
    ON CONFLICT (session_id, turn) DO UPDATE SET data = EXCLUDED.data
"""

SPEND_TODAY = """
    SELECT coalesce(sum((data->'totals'->>'cost')::float), 0) FROM traces
    WHERE created_at >= date_trunc('day', now())
"""

CREATE_ACTIONS = """
    CREATE TABLE IF NOT EXISTS crm_actions (
        id         BIGSERIAL PRIMARY KEY,
        session_id TEXT,
        data       JSONB,
        created_at TIMESTAMPTZ DEFAULT now()
    )
"""

CREATE_CHUNKS = f"""
    CREATE TABLE IF NOT EXISTS policy_chunks (
        id        TEXT PRIMARY KEY,
        doc       TEXT,
        section   TEXT,
        tier      TEXT,
        text      TEXT,
        embedding VECTOR({config.EMBED_DIMS})
    )
"""

INSERT_CHUNK = """
    INSERT INTO policy_chunks (id, doc, section, tier, text, embedding)
    VALUES (%(id)s, %(doc)s, %(section)s, %(tier)s, %(text)s, %(embedding)s::vector)
"""

# <=> is cosine distance, so 1 - distance is cosine similarity.
SEARCH_CHUNKS = """
    SELECT id, doc, section, tier, text, 1 - (embedding <=> %(embedding)s::vector) AS score
    FROM policy_chunks
    WHERE tier IN ('all', %(tier)s)
    ORDER BY score DESC
    LIMIT %(k)s
"""


def note_returned(connection) -> None:
    """Remember when a connection went back to the pool."""
    RETURNED[id(connection)] = time.monotonic()


def check_if_idle(connection) -> None:
    """Test a connection before use only if it sat idle long enough for Supabase to have closed it."""
    if time.monotonic() - RETURNED.get(id(connection), 0.0) > config.IDLE_CHECK_SECONDS:
        ConnectionPool.check_connection(connection)


@cache
def pool() -> ConnectionPool:
    """The app's one connection pool, opened on first use; raises if the database isn't reachable in 10 s."""
    shared = ConnectionPool(
        os.environ["DATABASE_URL"], kwargs={"autocommit": True, "prepare_threshold": 0},
        check=check_if_idle, reset=note_returned, open=True,
    )
    try:
        shared.wait(timeout=10)
    except Exception:
        shared.close()  # @cache won't keep the failed pool, so close its threads
        raise
    return shared


def vector_literal(values: list[float]) -> str:
    """The embedding as pgvector's text form, e.g. "[0.1,0.2]"."""
    return "[" + ",".join(str(value) for value in values) + "]"


def setup_chunks() -> None:
    """Create the vector extension and the policy_chunks table if missing, with row-level security on."""
    with pool().connection() as connection:
        connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
        connection.execute(CREATE_CHUNKS)
        connection.execute("ALTER TABLE policy_chunks ENABLE ROW LEVEL SECURITY")


def replace_chunks(rows: list[dict]) -> None:
    """Swap the table's rows for these in one transaction, so a search never sees it half written."""
    params = [row | {"embedding": vector_literal(row["embedding"])} for row in rows]
    with pool().connection() as connection, connection.transaction():
        connection.execute("TRUNCATE policy_chunks")
        with connection.cursor() as cursor:
            cursor.executemany(INSERT_CHUNK, params)


def search_chunks(embedding: list[float], tier: str, k: int) -> list[dict]:
    """The k chunks closest to the embedding among those for every plan or this tier, best score first."""
    params = {"embedding": vector_literal(embedding), "tier": tier, "k": k}
    with pool().connection() as connection, connection.cursor(row_factory=dict_row) as cursor:
        cursor.execute(SEARCH_CHUNKS, params)
        return cursor.fetchall()


def setup() -> None:
    """Create every table the app writes to, each with row-level security on."""
    setup_chunks()
    with pool().connection() as connection:
        for create, table in ((CREATE_TRACES, "traces"), (CREATE_ACTIONS, "crm_actions")):
            connection.execute(create)
            connection.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")


def checkpointer() -> PostgresSaver:
    """LangGraph's conversation memory on the shared pool, with its tables created and locked down."""
    saver = PostgresSaver(pool())
    saver.setup()
    with pool().connection() as connection:
        for table in CHECKPOINT_TABLES:
            connection.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
    return saver


def save_trace(session_id: str, turn: int, data: dict) -> None:
    """Store one turn's trace for the drawer, replacing any earlier row for the same turn."""
    with pool().connection() as connection:
        connection.execute(SAVE_TRACE, (session_id, turn, Jsonb(data)))


def load_traces(session_id: str) -> list[dict]:
    """Every saved turn trace for the session, oldest first."""
    with pool().connection() as connection:
        rows = connection.execute("SELECT data FROM traces WHERE session_id = %s ORDER BY turn", (session_id,))
        return [row[0] for row in rows.fetchall()]


def spend_today() -> float:
    """USD spent on model calls today (UTC), summed from the saved turn traces."""
    with pool().connection() as connection:
        return connection.execute(SPEND_TODAY).fetchone()[0]


def add_action(session_id: str, entry: dict) -> None:
    """Save one CRM action (credit, plan change or ticket) for the session."""
    with pool().connection() as connection:
        connection.execute("INSERT INTO crm_actions (session_id, data) VALUES (%s, %s)", (session_id, Jsonb(entry)))


def session_actions(session_id: str) -> list[dict]:
    """The session's CRM actions, oldest first."""
    with pool().connection() as connection:
        rows = connection.execute("SELECT data FROM crm_actions WHERE session_id = %s ORDER BY id", (session_id,))
        return [row[0] for row in rows.fetchall()]


def check() -> bool:
    """True when the database answers a trivial query, for the health check."""
    try:
        with pool().connection() as connection:
            connection.execute("SELECT 1")
    except Exception:  # the boundary: a health check reports a broken database, it doesn't raise
        return False
    return True
