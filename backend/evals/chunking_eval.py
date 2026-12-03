"""Chunking eval: the retrieval questions against the policy document chunked several ways.

    policy_document.md ─► characters + paragraphs inside each policy (200 / 400 / 800, the app's way)
                       ─► the same across policy boundaries (400 / 1600), whole policies,
                          and one chunk per `## ` section (a reference: real documents rarely have tidy sections)
                       ─► run (live): embed chunks and questions, top 4 by cosine in memory ─► results/chunking.md

Run with: python -m evals.chunking_eval
"""
import json
import math
import re
from itertools import pairwise

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import config, rag
from app.config import TOP_K
from app.ingest import SEPARATORS, chunks_of, parts_of
from evals.answers import (
    HERE, covered, load_questions, locate, plain_document, recall_of, reciprocal_rank, section_spans,
)

OVERLAP = 0.15
INSIDE = [200, 400, 800]
ACROSS = [400, 1600]
PRODUCTION = f"inside each policy, {config.CHUNK_CHARS} chars (the app)"


def inside_policies(size: int, plain: str) -> list[dict]:
    """The app's chunker at this size: characters and paragraphs, never crossing a policy."""
    chunks = chunks_of(config.POLICY_FILE.read_text(), size, int(size * OVERLAP))
    return [{"text": c["text"]} | locate(c["text"], plain) for c in chunks]


def across_policies(size: int, plain: str) -> list[dict]:
    """The same splitter run over the whole document, ignoring where one policy ends and the next begins."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=int(size * OVERLAP), separators=SEPARATORS,
                                              keep_separator="end", add_start_index=True)
    return [{"text": doc.page_content, "start": doc.metadata["start_index"],
             "end": doc.metadata["start_index"] + len(doc.page_content)} for doc in splitter.create_documents([plain])]


def whole_policies(plain: str) -> list[dict]:
    """One chunk per policy."""
    starts = [match.start() for match in re.finditer(r"^# ", plain, flags=re.MULTILINE)] + [len(plain)]
    return [{"text": plain[a:b].strip(), "start": a, "end": b} for a, b in pairwise(starts)]


def policy_spans(plain: str) -> list[dict]:
    """Each policy's tier and position in the plain document."""
    tiers = [part["tier"] for part in parts_of(config.POLICY_FILE.read_text())]
    return [span | {"tier": tier} for span, tier in zip(whole_policies(plain), tiers, strict=True)]


def overlap(a: dict, b: dict) -> int:
    """How many characters two spans share."""
    return max(0, min(a["end"], b["end"]) - max(a["start"], b["start"]))


def strategies(plain: str, sections: list[dict]) -> dict[str, list[dict]]:
    """Every chunking to compare, each chunk tagged with the plans whose text it holds."""
    chunkings = {f"inside each policy, {size} chars" + (" (the app)" if size == config.CHUNK_CHARS else ""):
                 inside_policies(size, plain) for size in INSIDE}
    chunkings |= {f"across policies, {size} chars": across_policies(size, plain) for size in ACROSS}
    chunkings["whole policies"] = whole_policies(plain)
    chunkings["one per section (reference)"] = [{key: s[key] for key in ("text", "start", "end")} for s in sections]
    policies = policy_spans(plain)
    for chunks in chunkings.values():
        for chunk in chunks:
            chunk["tiers"] = sorted({p["tier"] for p in policies if overlap(chunk, p)})
    return chunkings


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity of two vectors."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def run(questions: list[dict], chunkings: dict[str, list[dict]]) -> list[dict]:
    """One row per chunking and question with its top-k chunks (live: embeds everything once)."""
    asked = [q | {"vector": rag.embed_query(q["question"])} for q in questions]
    rows = []
    for name, chunks in chunkings.items():
        for chunk, vector in zip(chunks, rag.embed_documents([c["text"] for c in chunks]), strict=True):
            chunk["vector"] = vector
        for question in asked:
            visible = [c for c in chunks if {"all", question["tier"]} & set(c["tiers"])]
            ranked = sorted(visible, key=lambda c: cosine(question["vector"], c["vector"]), reverse=True)[:TOP_K]
            hits = [{key: c[key] for key in ("start", "end", "tiers")} | {"score": cosine(question["vector"], c["vector"])}
                    for c in ranked]
            rows.append({"chunking": name, "id": question["id"], "tier": question["tier"],
                         "expected": question["expected"], "hits": hits})
    return rows


def separation(answerable: list[float], unanswerable: list[float]) -> float:
    """The chance an answerable question's top score beats an unanswerable one's (1.0 = perfectly separable)."""
    pairs = [(a > u) + 0.5 * (a == u) for a in answerable for u in unanswerable]
    return sum(pairs) / len(pairs)


def best_threshold_mistakes(answerable: list[float], unanswerable: list[float]) -> int:
    """The fewest questions any single score threshold gets wrong (answerable blocked plus unanswerable passed)."""
    candidates = sorted(answerable + unanswerable) + [math.inf]
    return min(sum(a < t for a in answerable) + sum(u >= t for u in unanswerable) for t in candidates)


def answer_stats(answerable: list[dict], sections: dict[str, dict]) -> tuple[float, float, float]:
    """Mean recall, MRR and mean answer share over the answerable rows."""
    recall, ranks, signal = [], [], []
    for row in answerable:
        recall.append(recall_of(row["expected"], row["hits"], sections))
        ranks.append(reciprocal_rank(row["expected"], row["hits"], sections))
        read = sum(hit["end"] - hit["start"] for hit in row["hits"])
        signal.append(sum(covered(sections[i], row["hits"]) for i in row["expected"]) / read if read else 0.0)
    return sum(recall) / len(recall), sum(ranks) / len(ranks), sum(signal) / len(signal)


def by_k(rows: list[dict], sections: list[dict]) -> list[dict]:
    """Recall and tokens read for the app's chunking when only the top k are kept, for k = 1 to TOP_K."""
    by_id = {s["id"]: s for s in sections}
    mine = [row for row in rows if row["chunking"] == PRODUCTION]
    lines = []
    for k in range(1, TOP_K + 1):
        cut = [row | {"hits": row["hits"][:k]} for row in mine]
        recall, _, _ = answer_stats([row for row in cut if row["expected"]], by_id)
        read = sum(hit["end"] - hit["start"] for row in cut for hit in row["hits"]) / len(cut) / 4
        lines.append({"k": k, "recall": recall, "context_tokens": round(read)})
    return lines


def score(rows: list[dict], chunkings: dict[str, list[dict]], sections: list[dict]) -> list[dict]:
    """One line of trade-offs per chunking."""
    by_id = {s["id"]: s for s in sections}
    lines = []
    for name, chunks in chunkings.items():
        mine = [row for row in rows if row["chunking"] == name]
        answerable = [row for row in mine if row["expected"]]
        recall, mrr, signal = answer_stats(answerable, by_id)
        hits = [hit for row in mine for hit in row["hits"]]
        leaks = [hit for row in mine for hit in row["hits"] if set(hit["tiers"]) - {"all", row["tier"]}]
        tops = {row["id"]: row["hits"][0]["score"] if row["hits"] else 0.0 for row in mine}
        answerable_tops = [tops[r["id"]] for r in answerable]
        unanswerable_tops = [tops[r["id"]] for r in mine if not r["expected"]]
        lines.append({
            "chunking": name,
            "chunks": len(chunks),
            "avg_tokens": round(sum(len(c["text"]) for c in chunks) / len(chunks) / 4),
            "recall": recall,
            "mrr": mrr,
            "signal": signal,
            "context_tokens": round(sum(hit["end"] - hit["start"] for hit in hits) / len(mine) / 4),
            "separation": separation(answerable_tops, unanswerable_tops),
            "mistakes": best_threshold_mistakes(answerable_tops, unanswerable_tops),
            "leaks": len(leaks) / len(hits) if hits else 0.0,
        })
    return lines


def report(lines: list[dict], ks: list[dict], questions: int) -> str:
    """The trade-off tables as markdown."""
    header = ("| chunking | chunks | avg tokens | recall@4 | MRR | answer share of what's read | tokens read per search "
              "| separation | best-threshold mistakes | other plans' text |")
    table = [header, "|---|---|---|---|---|---|---|---|---|---|"]
    table += [f"| {x['chunking']} | {x['chunks']} | {x['avg_tokens']} | {x['recall']:.2f} | {x['mrr']:.2f} | {x['signal']:.0%} "
              f"| {x['context_tokens']} | {x['separation']:.2f} | {x['mistakes']} of {questions} | {x['leaks']:.0%} |"
              for x in lines]
    k_table = ["| k | recall@k | tokens read per search |", "|---|---|---|"]
    k_table += [f"| {x['k']} | {x['recall']:.2f} | {x['context_tokens']} |" for x in ks]
    return (f"# Chunking eval\n\n{questions} questions, top {TOP_K} chunks each, {OVERLAP:.0%} overlap. Chunks split "
            "at paragraph, sentence, then line breaks; headings are not used to split.\n\n" + "\n".join(table) + "\n\n"
            "- **recall@4**: share of answerable questions whose answering passage is at least 90% inside the "
            "retrieved chunks.\n"
            "- **MRR**: 1 / the rank of the first chunk that is mostly the answer, averaged (1.00 = always first).\n"
            "- **answer share**: how much of the text the model reads is the answer; the rest is noise it pays for.\n"
            "- **separation**: chance an answerable question's best score beats an unanswerable one's "
            "(1.00 = a threshold can split them perfectly).\n"
            "- **best-threshold mistakes**: questions the best possible MIN_SCORE still gets wrong.\n"
            "- **other plans' text**: retrieved chunks holding text from a plan the asker can't see.\n\n"
            "## The app's chunking at each k\n\n" + "\n".join(k_table) + "\n")


def main() -> None:
    """Run the eval live and write results/chunking.md."""
    plain = plain_document()
    sections = section_spans(plain)
    chunkings = strategies(plain, sections)
    questions = load_questions()
    rows = run(questions, chunkings)
    (HERE / "runs").mkdir(exist_ok=True)
    (HERE / "runs" / "chunking.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    text = report(score(rows, chunkings, sections), by_k(rows, sections), len(questions))
    (HERE / "results" / "chunking.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
