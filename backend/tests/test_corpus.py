"""Tests for the policy corpus and its chunker: shape of the files, ids the UI cites, and the facts."""
import re

from app import config
from app.data import CREDIT_LIMITS, SLA_HOURS
from app.ingest import all_chunks, chunks_of, read_policy, slug

POLICY_FILES = sorted(config.POLICY_DIR.glob("*.md"))
TIERS = {"all", "free", "pro", "enterprise"}


def chunk_text(doc: str) -> str:
    """Every chunk of one document joined into a single string."""
    return "\n".join(c["text"] for c in all_chunks() if c["doc"] == doc)


def test_slug_makes_lowercase_hyphenated_ids():
    assert slug("How credits work") == "how-credits-work"
    assert slug("  Pro & Enterprise: SSO!  ") == "pro-enterprise-sso"


def test_there_are_twelve_policy_files():
    assert len(POLICY_FILES) == 12


def test_every_policy_has_a_title_id_and_valid_tier():
    for path in POLICY_FILES:
        meta, _ = read_policy(path)
        assert meta["title"], path.name
        assert meta["id"], path.name
        assert meta["tier"] in TIERS, path.name


def test_policy_ids_follow_the_file_names():
    for path in POLICY_FILES:
        meta, _ = read_policy(path)
        expected = "billing" if path.stem == "billing-and-invoices" else path.stem
        assert meta["id"] == expected


def test_chunk_ids_are_unique_and_slugged():
    ids = [c["id"] for c in all_chunks()]
    assert len(ids) == len(set(ids))
    for chunk_id in ids:
        assert re.fullmatch(r"[a-z0-9-]+#[a-z0-9-]+", chunk_id), chunk_id


def test_each_file_has_three_to_six_sections():
    for path in POLICY_FILES:
        assert 3 <= len(chunks_of(path)) <= 6, path.name


def test_chunk_text_starts_with_title_and_section():
    for path in POLICY_FILES:
        meta, _ = read_policy(path)
        for chunk in chunks_of(path):
            assert chunk["text"].startswith(f"{meta['title']} › {chunk['section']}\n\n")
            assert chunk["text"].split("\n\n", 1)[1].strip()


def test_policies_match_the_mock_data():
    support = chunk_text("support-and-escalation")
    for hours in SLA_HOURS.values():
        assert f"{hours} hours" in support
    refunds = chunk_text("refunds-and-credits")
    for limit in CREDIT_LIMITS.values():
        if limit:
            assert f"${limit:,}" in refunds
    assert "$49.00" in chunk_text("plans-and-pricing")


def test_the_ids_the_ui_design_uses_exist():
    ids = {c["id"] for c in all_chunks()}
    assert {
        "refunds-and-credits#duplicate-charges",
        "refunds-and-credits#how-credits-work",
        "billing#double-charges",
        "billing#invoice-timing",
    } <= ids


def test_uncovered_topics_stay_uncovered():
    for chunk in all_chunks():
        text = chunk["text"].lower()
        assert "nonprofit" not in text
        assert "price match" not in text
