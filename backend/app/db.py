"""The Postgres connection pool and the three things it stores: policies, conversations and traces.

    ingest --setup_chunks, replace_chunks--> policy_chunks (Supabase Postgres + pgvector)
    rag    --search_chunks-----------------> the k nearest chunks the plan can see, with scores
    agent  --checkpointer()----------------> LangGraph's checkpoint tables (the conversation memory)
    server --save_trace, load_traces-------> traces (one row per turn, for the observability drawer)

One pool serves the whole app. It opens on first use, not at import, so tests and the server can
import this module without a database. Vectors travel as text literals cast with `::vector`, so the
pgvector Python package isn't needed. Every table we create gets row-level security, so Supabase's
public web API can't read it (W11a.2's "one security step"); our connection string logs in as the
owner, which can still read and write.
"""
import os
from functools import cache

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from app import config

# The tables PostgresSaver.setup() creates. Conversations live here, so they get RLS like ours.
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

# A retried turn number overwrites its row instead of failing on the primary key.
SAVE_TRACE = """
    INSERT INTO traces (session_id, turn, data) VALUES (%s, %s, %s)
    ON CONFLICT (session_id, turn) DO UPDATE SET data = EXCLUDED.data
"""

# No vector index: at ~60 rows an exact scan is faster than any index and always correct.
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

# <=> is pgvector's cosine distance, so 1 - distance is the cosine similarity (1 = same direction).
SEARCH_CHUNKS = """
    SELECT id, doc, section, tier, text, 1 - (embedding <=> %(embedding)s::vector) AS score
    FROM policy_chunks
    WHERE tier IN ('all', %(tier)s)
    ORDER BY score DESC
    LIMIT %(k)s
"""


@cache
def pool() -> ConnectionPool:
    """The app's one connection pool, opened on first use; raises if the database isn't reachable in 10 s."""
    # The kwargs LangGraph's PostgresSaver connects with (W11a.2), so the checkpointer can share this pool.
    shared = ConnectionPool(
        os.environ["DATABASE_URL"], kwargs={"autocommit": True, "prepare_threshold": 0}, open=True
    )
    try:
        shared.wait(timeout=10)
    except Exception:
        # @cache doesn't keep a failed call, so the next call builds a new pool. Close this one, or
        # every retry while the database is down would leave its worker threads running.
        shared.close()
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
    """Create every table the app writes to (policies and traces), each with row-level security on."""
    setup_chunks()
    with pool().connection() as connection:
        connection.execute(CREATE_TRACES)
        connection.execute("ALTER TABLE traces ENABLE ROW LEVEL SECURITY")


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


def check() -> bool:
    """True when the database answers a trivial query, for the health check."""
    try:
        with pool().connection() as connection:
            connection.execute("SELECT 1")
    except Exception:  # the boundary: a health check reports a broken database, it doesn't raise
        return False
    return True
