"""Policy retrieval: embed the question, find the nearest passages, then check they answer it.

    search(query, tier)
       │  embed the query
       ▼
     top 4 chunks where tier IN ('all', tier), by cosine similarity
       │
       ├─ embedding or database fails ───────────────────► unavailable
       ├─ no chunks, or best score < MIN_SCORE ──────────► below_threshold   (no model call)
       ▼
     grade: do these passages answer the query?            (structured output, one call_model)
       ├─ no model gave a verdict ─► unavailable
       └─ answers | partial | none

Confidence has two stages. The score threshold (MIN_SCORE) is free and catches clearly off-topic
questions. The grader is one model call that catches passages which are on topic but don't answer
the question. Grading happens before the agent writes its reply, not after: a check on a streamed
reply could only take back words the customer has already read or heard.

Gemini embeds questions and passages with different task types (RETRIEVAL_QUERY at search,
RETRIEVAL_DOCUMENT at ingest), so that a question lands near the passage that answers it.
"""
import time
from functools import cache
from typing import Literal
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pydantic import BaseModel

from app import db
from app.config import EMBED_DIMS, EMBED_MODEL, GRADE_LABEL, MIN_SCORE, TOP_K
from app.models import call_model, load_models
from app.prompts import GRADE_PROMPT
from app.util import emit


class Grade(BaseModel):
    """The grader's verdict on whether the passages answer the question, with a one-line reason."""
    verdict: Literal["answers", "partial", "none"]
    reason: str


@cache
def embedder() -> GoogleGenerativeAIEmbeddings:
    """The Gemini embedding model, built once."""
    return GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, output_dimensionality=EMBED_DIMS)


def embed_query(text: str) -> list[float]:
    """The embedding of a customer's question."""
    # The wrapper defaults to these task types too; naming them keeps the choice visible.
    return embedder().embed_query(text, task_type="RETRIEVAL_QUERY")


def embed_documents(texts: list[str]) -> list[list[float]]:
    """The embeddings of policy passages, in the same order."""
    return embedder().embed_documents(texts, task_type="RETRIEVAL_DOCUMENT")


def format_passages(hits: list[dict]) -> str:
    """The passages as text for a model, each headed by the id the agent cites."""
    return "\n\n".join(f"[{hit['id']}] {hit['doc']} › {hit['section']}\n{hit['text']}" for hit in hits)


def grade(query: str, passages: list[dict], config: RunnableConfig | None = None) -> Grade | None:
    """The grader's verdict on whether the passages answer the query, or None when no model gave one."""
    graders = [(name, model.with_structured_output(Grade, include_raw=True)) for name, model in load_models()]
    prompt = GRADE_PROMPT.format(query=query, passages=format_passages(passages))
    result = call_model(graders, [HumanMessage(content=prompt)], "grade", config)
    # A reply that didn't parse has parsed=None: passages nobody checked must never count as support.
    return result["parsed"] if result else None


def outcome(hits: list[dict], verdict: str, reason: str) -> dict:
    """The search result as a plain dict; best is the top score, or None when nothing was found."""
    return {"hits": hits, "verdict": verdict, "reason": reason, "best": hits[0]["score"] if hits else None}


def search(query: str, tier: str, config: RunnableConfig | None = None) -> dict:
    """The nearest passages this tier can see, with a verdict on whether they answer the query."""
    try:
        hits = db.search_chunks(embed_query(query), tier, TOP_K)
    except Exception as error:  # the boundary: the embedding service (or the database) is down
        return outcome([], "unavailable", f"search failed ({type(error).__name__})")
    if not hits:
        return outcome(hits, "below_threshold", "no passages for this plan")
    if hits[0]["score"] < MIN_SCORE:
        return outcome(hits, "below_threshold", f"best score {hits[0]['score']:.2f} is under {MIN_SCORE}")
    step = {"type": "step", "id": f"grade-{uuid4().hex[:8]}", "kind": "check", "label": GRADE_LABEL}
    emit(step | {"status": "running"})
    started = time.monotonic()
    graded = grade(query, hits, config)
    verdict = graded.verdict if graded else "unavailable"
    emit(step | {"status": "done", "ms": int((time.monotonic() - started) * 1000), "detail": verdict})
    if graded is None:
        return outcome(hits, verdict, "no model could grade the passages")
    return outcome(hits, verdict, graded.reason)
