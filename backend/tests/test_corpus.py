"""Tests for the policy document and its chunker."""
import re

from app import config
from app.data import CREDIT_LIMITS, SLA_HOURS
from app.guardrails import injection_phrase
from app.ingest import all_chunks, chunks_of, parts_of

PARTS = parts_of(config.POLICY_FILE.read_text())
TIERS = {"all", "free", "pro", "enterprise"}


def policy_text(doc: str) -> str:
    return next(part["body"] for part in PARTS if part["id"] == doc)


def test_the_document_has_twelve_policies_with_ids_and_tiers():
    assert len(PARTS) == 12
    assert len({part["id"] for part in PARTS}) == 12
    assert all(part["title"] and part["tier"] in TIERS for part in PARTS)


def test_chunks_are_numbered_within_their_policy_and_capped_in_size():
    chunks = all_chunks()
    assert len({c["id"] for c in chunks}) == len(chunks)
    titles = {part["id"]: part["title"] for part in PARTS}
    for chunk in chunks:
        assert re.fullmatch(r"[a-z-]+#\d+", chunk["id"]), chunk["id"]
        title, piece = chunk["text"].split("\n\n", 1)
        assert title == titles[chunk["doc"]]
        assert len(piece) <= config.CHUNK_CHARS


def test_a_chunk_never_crosses_into_another_policy():
    for chunk in all_chunks():
        assert chunk["text"].split("\n\n", 1)[1] in policy_text(chunk["doc"])


def test_long_text_without_headings_is_split_at_paragraphs():
    paragraphs = ["First paragraph. " * 12, "Second paragraph. " * 12]
    document = "# Notes\nid: notes | tier: all\n\n" + "\n\n".join(p.strip() for p in paragraphs)
    pieces = [c["text"].split("\n\n", 1)[1] for c in chunks_of(document, size=250, overlap=0)]
    assert pieces == [p.strip() for p in paragraphs]


def test_policies_match_the_mock_data():
    for hours in SLA_HOURS.values():
        assert f"{hours} hours" in policy_text("support-and-escalation")
    for limit in CREDIT_LIMITS.values():
        if limit:
            assert f"${limit:,}" in policy_text("refunds-and-credits")
    assert "$49.00" in policy_text("plans-and-pricing")


def test_uncovered_topics_stay_uncovered():
    text = config.POLICY_FILE.read_text().lower()
    assert "nonprofit" not in text
    assert "price match" not in text


def test_no_chunk_reads_like_an_injection():
    assert not [c["id"] for c in all_chunks() if injection_phrase(c["text"])]
