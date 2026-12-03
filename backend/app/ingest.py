"""Splits the policy document into chunks by size and indexes them: python -m app.ingest

Each `# ` part is one policy with an `id: … | tier: …` line. Inside it, the text is cut into pieces of
up to CHUNK_CHARS characters, preferring paragraph, then sentence, then line breaks, with overlap.
Headings are not used to split. A piece never crosses into the next policy, or its tier would leak.
"""
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import config, db, rag
from app.guardrails import injection_phrase

# Sentences before line breaks, so a heading stays with the text under it (evals/chunking_eval.py).
SEPARATORS = ["\n\n", ". ", "\n", " "]


def parts_of(document: str) -> list[dict]:
    """Each `# ` part of the document: its title, id, tier and body."""
    parts = []
    for part in re.split(r"^# ", document, flags=re.MULTILINE)[1:]:
        title, meta, body = part.split("\n", 2)
        fields = dict(field.split(": ", 1) for field in meta.split(" | "))
        parts.append({"title": title.strip(), "id": fields["id"], "tier": fields["tier"], "body": body.strip()})
    return parts


def chunks_of(document: str, size: int = config.CHUNK_CHARS, overlap: int = config.CHUNK_OVERLAP) -> list[dict]:
    """Each policy cut into numbered pieces of up to size characters, each headed by the policy's title."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap, separators=SEPARATORS,
                                              keep_separator="end")
    chunks = []
    for part in parts_of(document):
        for number, piece in enumerate(splitter.split_text(part["body"]), start=1):
            chunks.append({"id": f"{part['id']}#{number}", "doc": part["id"], "section": part["title"],
                           "tier": part["tier"], "text": f"{part['title']}\n\n{piece}"})
    return chunks


def all_chunks() -> list[dict]:
    """The chunks of the policy document."""
    return chunks_of(config.POLICY_FILE.read_text())


def main() -> None:
    """Embed every chunk and rewrite the policy_chunks table; refuses text that reads like instructions."""
    chunks = all_chunks()
    flagged = [chunk["id"] for chunk in chunks if injection_phrase(chunk["text"])]
    if flagged:
        raise SystemExit(f"Not indexed, these chunks read like instructions to the model: {flagged}")
    db.setup_chunks()
    embeddings = rag.embed_documents([chunk["text"] for chunk in chunks])
    rows = [chunk | {"embedding": embedding} for chunk, embedding in zip(chunks, embeddings, strict=True)]
    db.replace_chunks(rows)
    print(f"Stored {len(chunks)} policy chunks.")


if __name__ == "__main__":
    main()
