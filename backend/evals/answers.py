"""The answer key shared by the retrieval evals: the questions, and where each answering passage sits.

Answers are marked by position in the document, not by chunk id, so any chunking can be scored.
"""
import json
import re
from pathlib import Path

from app import config
from app.ingest import parts_of

HERE = Path(__file__).resolve().parent
# A passage counts as retrieved when this share of it is in the top-k chunks.
FOUND = 0.9


def load_questions() -> list[dict]:
    """The rows of questions.jsonl; "expected" names the `## ` passages that answer each one."""
    return [json.loads(line) for line in (HERE / "questions.jsonl").read_text().splitlines() if line.strip()]


def slug(text: str) -> str:
    """The lowercase, hyphenated form of a heading."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def plain_document() -> str:
    """The policy document without its id | tier lines."""
    return re.sub(r"^id: .*\n", "", config.POLICY_FILE.read_text(), flags=re.MULTILINE)


def section_spans(plain: str) -> list[dict]:
    """Each `## ` passage's id (doc#heading), tier, text and position in the plain document."""
    spans = []
    for part in parts_of(config.POLICY_FILE.read_text()):
        for section in re.split(r"^## ", part["body"], flags=re.MULTILINE)[1:]:
            heading, _, body = section.partition("\n")
            body = body.strip()
            start = plain.index(body)
            spans.append({"id": f"{part['id']}#{slug(heading)}", "tier": part["tier"], "start": start,
                          "end": start + len(body), "text": f"{part['title']} › {heading.strip()}\n\n{body}"})
    return spans


def locate(text: str, plain: str) -> dict:
    """Where a chunk headed by its title (title, blank line, text) sits in the plain document."""
    body = text.split("\n\n", 1)[1]
    start = plain.index(body)
    return {"start": start, "end": start + len(body)}


def covered(section: dict, hits: list[dict]) -> int:
    """How many characters of the section the hits contain, counting overlaps between hits once."""
    marks = set()
    for hit in hits:
        marks.update(range(max(section["start"], hit["start"]), min(section["end"], hit["end"])))
    return len(marks)


def recall_of(expected: list[str], hits: list[dict], sections: dict[str, dict]) -> float:
    """The share of the expected passages that are at least FOUND inside the hits."""
    found = [covered(sections[i], hits) / (sections[i]["end"] - sections[i]["start"]) >= FOUND for i in expected]
    return sum(found) / len(found)


def relevant(hit: dict, section: dict) -> bool:
    """True when at least half of the hit, or half of the passage, is that passage's text."""
    shared = covered(section, [hit])
    return shared > 0 and shared >= 0.5 * min(hit["end"] - hit["start"], section["end"] - section["start"])


def reciprocal_rank(expected: list[str], hits: list[dict], sections: dict[str, dict]) -> float:
    """1 / the rank of the first hit relevant to an expected passage, or 0 when none is (MRR averages it)."""
    for rank, hit in enumerate(hits, start=1):
        if any(relevant(hit, sections[i]) for i in expected):
            return 1 / rank
    return 0.0
