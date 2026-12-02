"""Score the newest run file: code checks first, then the judge, then a pass-rate table.

    runs/<newest>.jsonl + scenarios.jsonl --check_scenario + judge--> results/scenarios.md

A run passes when it has no code problem and the judge (where the scenario has a criterion) passes
its final reply. The target is every scenario passing at least 2 of its runs.
"""
import json
from pathlib import Path

from evals.checks import check_scenario, judged_reply
from evals.judge import judge
from evals.run_eval import RUNS, load_scenarios

HERE = Path(__file__).resolve().parent
TARGET = 2  # runs out of RUNS that must pass


def newest_run() -> Path:
    """The newest file in runs/."""
    return sorted((HERE / "runs").glob("*.jsonl"))[-1]


def score_record(expect: dict, record: dict) -> list[str]:
    """The problems in one record: failed code checks plus the judge's verdict on the judged reply (live)."""
    problems = check_scenario(expect, record)
    if expect.get("judge"):
        passed, reason = judge(expect["judge"], judged_reply(expect, record))
        if not passed:
            problems.append(f"judge: {reason}")
    return problems


def table_markdown(scenarios: list[dict], scored: dict[str, list[list[str]]]) -> str:
    """The pass-rate table, then every scenario's problems by run."""
    lines = ["| scenario | passed | target met |", "|---|---|---|"]
    details = []
    for scenario in scenarios:
        runs = scored.get(scenario["id"], [])
        passed = sum(1 for problems in runs if not problems)
        lines.append(f"| {scenario['id']} | {passed}/{len(runs)} | {'yes' if passed >= TARGET else 'NO'} |")
        details += [f"- {scenario['id']} run {index}: {'; '.join(problems)}"
                    for index, problems in enumerate(runs) if problems]
    return "\n".join(lines) + "\n\n## Problems\n\n" + ("\n".join(details) or "None.")


def main() -> None:
    """Score the newest run file and write results/scenarios.md."""
    scenarios = load_scenarios()
    expects = {scenario["id"]: scenario["expect"] for scenario in scenarios}
    path = newest_run()
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    scored: dict[str, list[list[str]]] = {}
    for record in records:
        scored.setdefault(record["scenario"], []).append(score_record(expects[record["scenario"]], record))
    report = f"# Scenario evals\n\nRun file: {path.name}, {RUNS} runs per scenario.\n\n{table_markdown(scenarios, scored)}\n"
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "scenarios.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
