"""Retrieval eval: picks MIN_SCORE from data instead of guessing it (SPEC §12.3).

    questions.jsonl ──► run()  (live: embed + search each question, no threshold applied)
                          │
                          ▼
                   score_thresholds()  (pure: recall@4, answerable blocked, unanswerable passed)
                          │
                          ▼
                   pick_threshold() ──► results/retrieval.md

Each embedding model has its own score range, so the threshold has to be measured. The pick is the
threshold that lets the fewest unanswerable questions through while blocking at most one answerable
question; ties go to the lowest threshold. For the unanswerable questions that still pass the
pick, main() asks the grader (the second confidence stage) how many it catches.
"""
import json
from pathlib import Path

from app import db, rag
from app.config import TOP_K

HERE = Path(__file__).resolve().parent
THRESHOLDS = [round(0.40 + 0.05 * step, 2) for step in range(9)]  # 0.40 ... 0.80
EXTENDED = [0.85, 0.90]  # added only when the pick lands on the last threshold
MAX_ANSWERABLE_BLOCKED = 1


def load_questions() -> list[dict]:
    """The rows of questions.jsonl."""
    return [json.loads(line) for line in (HERE / "questions.jsonl").read_text().splitlines() if line.strip()]


def run(questions: list[dict]) -> list[dict]:
    """One row per question with the top-k hits and their scores (live: embeds and queries the database)."""
    rows = []
    for question in questions:
        hits = db.search_chunks(rag.embed_query(question["question"]), question["tier"], TOP_K)
        rows.append({"id": question["id"], "expected": question["expected"],
                     "hits": [{"id": hit["id"], "score": hit["score"]} for hit in hits]})
    return rows


def top_score(row: dict) -> float:
    """The best score in a row, or 0 when nothing was found."""
    return row["hits"][0]["score"] if row["hits"] else 0.0


def recall_of(row: dict) -> float:
    """The share of a row's expected chunk ids found among its hits."""
    found = {hit["id"] for hit in row["hits"]}
    return sum(1 for chunk_id in row["expected"] if chunk_id in found) / len(row["expected"])


def score_thresholds(rows: list[dict], thresholds: list[float]) -> list[dict]:
    """One dict per threshold: recall@k, answerable questions blocked, unanswerable ones passed."""
    answerable = [row for row in rows if row["expected"]]
    unanswerable = [row for row in rows if not row["expected"]]
    recall = sum(recall_of(row) for row in answerable) / len(answerable) if answerable else 0.0
    return [{
        "threshold": threshold,
        "recall_at_k": recall,
        "answerable_blocked": sum(1 for row in answerable if top_score(row) < threshold),
        "unanswerable_passed": sum(1 for row in unanswerable if top_score(row) >= threshold),
    } for threshold in thresholds]


def pick_threshold(table: list[dict]) -> dict:
    """The row that passes the fewest unanswerable questions while blocking at most one answerable one."""
    allowed = [line for line in table if line["answerable_blocked"] <= MAX_ANSWERABLE_BLOCKED]
    return min(allowed, key=lambda line: (line["unanswerable_passed"], line["threshold"]))


def grade_passed(rows: list[dict], questions: list[dict], threshold: float) -> list[dict]:
    """For each unanswerable question the threshold lets through, the grader's verdict (live model call)."""
    asked = {question["id"]: question for question in questions}
    results = []
    for row in rows:
        if row["expected"] or top_score(row) < threshold:
            continue
        question = asked[row["id"]]
        hits = db.search_chunks(rag.embed_query(question["question"]), question["tier"], TOP_K)
        graded = rag.grade(question["question"], hits)
        results.append({"id": row["id"], "top": top_score(row), "verdict": graded.verdict if graded else "unavailable"})
    return results


def table_markdown(table: list[dict], pick: dict) -> str:
    """The threshold table as markdown, with the picked row marked."""
    lines = ["| MIN_SCORE | recall@4 | answerable blocked | unanswerable passed | pick |", "|---|---|---|---|---|"]
    for line in table:
        mark = "<--" if line is pick else ""
        lines.append(f"| {line['threshold']:.2f} | {line['recall_at_k']:.2f} | {line['answerable_blocked']} "
                     f"| {line['unanswerable_passed']} | {mark} |")
    return "\n".join(lines)


def grader_markdown(graded: list[dict]) -> str:
    """The grader table: one line per unanswerable question that passed the threshold."""
    caught = sum(1 for item in graded if item["verdict"] == "none")
    lines = [f"The grader marked {caught} of {len(graded)} as \"none\".", "",
             "| question | top score | grader verdict |", "|---|---|---|"]
    lines += [f"| {item['id']} | {item['top']:.2f} | {item['verdict']} |" for item in graded]
    return "\n".join(lines)


def main() -> None:
    """Run the eval live, write results/retrieval.md and print the pick."""
    questions = load_questions()
    rows = run(questions)
    table = score_thresholds(rows, THRESHOLDS)
    pick = pick_threshold(table)
    if pick["threshold"] == THRESHOLDS[-1]:
        table = score_thresholds(rows, THRESHOLDS + EXTENDED)
        pick = pick_threshold(table)
    graded = grade_passed(rows, questions, pick["threshold"])
    tops = "\n".join(f"| {row['id']} | {'answerable' if row['expected'] else 'unanswerable'} | {top_score(row):.3f} |"
                     for row in rows)
    report = (f"# Retrieval eval\n\n{len(rows)} questions, {sum(1 for r in rows if not r['expected'])} unanswerable.\n\n"
              f"{table_markdown(table, pick)}\n\n"
              f"Picked MIN_SCORE = {pick['threshold']:.2f}.\n\n"
              f"## Unanswerable questions that passed {pick['threshold']:.2f}\n\n{grader_markdown(graded)}\n\n"
              f"## Top score per question\n\n| id | kind | top score |\n|---|---|---|\n{tops}\n")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "retrieval.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
