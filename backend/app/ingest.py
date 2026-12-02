"""Turns the policy markdown files into chunks, one per `## ` section.

    policies/*.md --read_policy--> (front matter, body)
                  --chunks_of----> one chunk per section, prefixed "Title › Section"
                  --all_chunks---> every chunk, ready to embed
                  --main---------> embedded and written to policy_chunks   (python -m app.ingest)

The prefix makes each chunk make sense on its own once it is retrieved without its file.
`main` rewrites the whole table each run, so it is safe to run again after any policy edit.
"""
import re
from pathlib import Path

from app import config, db, rag


def slug(text: str) -> str:
    """The lowercase, hyphenated form of a heading, used in chunk ids."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def read_policy(path: Path) -> tuple[dict, str]:
    """The front matter (title, id, tier) and the body of one policy file."""
    _, front, body = path.read_text().split("---\n", 2)
    meta = {}
    for line in front.strip().splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta, body


def chunks_of(path: Path) -> list[dict]:
    """One chunk per `## ` section of a policy file."""
    meta, body = read_policy(path)
    chunks = []
    for section in re.split(r"^## ", body, flags=re.MULTILINE)[1:]:
        heading, _, text = section.partition("\n")
        heading = heading.strip()
        chunks.append({
            "id": f"{meta['id']}#{slug(heading)}",
            "doc": meta["id"],
            "section": heading,
            "tier": meta["tier"],
            "text": f"{meta['title']} › {heading}\n\n{text.strip()}",
        })
    return chunks


def all_chunks() -> list[dict]:
    """The chunks of every policy file, in file-name order."""
    return [chunk for path in sorted(config.POLICY_DIR.glob("*.md")) for chunk in chunks_of(path)]


def main() -> None:
    """Embed every chunk and rewrite the policy_chunks table, then print how many were stored."""
    db.setup_chunks()
    chunks = all_chunks()
    embeddings = rag.embed_documents([chunk["text"] for chunk in chunks])
    rows = [chunk | {"embedding": embedding} for chunk, embedding in zip(chunks, embeddings, strict=True)]
    db.replace_chunks(rows)
    print(f"Stored {len(chunks)} policy chunks.")


if __name__ == "__main__":
    main()
