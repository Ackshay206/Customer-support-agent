"""Run every scenario live and save the raw records; scoring is a separate step (score_eval.py).

    scenarios.jsonl --each scenario x RUNS--> fresh agent + fresh session --> runs/<timestamp>.jsonl

Each run gets its own in-memory agent and session id, and the mock data is reset first, so one run
can't leak a credit or a verified customer into the next. A record holds what the checks need:
the tool calls (tagged with the turn they happened in), the action log, the replies and the chunk
ids search_policy returned.
"""
import json
import time
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from app import data
from app.agent import build_agent, human, turn_config
from app.models import load_models
from app.util import text_of

HERE = Path(__file__).resolve().parent
RUNS = 3  # enough to see flakiness; the target is 2 of 3 per scenario


def load_scenarios() -> list[dict]:
    """The rows of scenarios.jsonl."""
    return [json.loads(line) for line in (HERE / "scenarios.jsonl").read_text().splitlines() if line.strip()]


def calls_and_sources(messages: list) -> tuple[list[dict], list[str]]:
    """The tool calls (tagged with their 0-based turn) and the chunk ids search_policy returned."""
    calls, sources, turn = [], [], -1
    for message in messages:
        if isinstance(message, HumanMessage):
            turn += 1
        elif isinstance(message, AIMessage):
            calls += [{"turn": turn, "name": call["name"], "args": call["args"]} for call in message.tool_calls]
        elif isinstance(message, ToolMessage) and message.name == "search_policy":
            sources += [source["id"] for source in (message.artifact or {}).get("sources", [])]
    return calls, sources


def run_scenario(scenario: dict, run: int) -> dict:
    """One record: the scenario played through a fresh agent and session (live model calls)."""
    data.reset()
    agent = build_agent(load_models(), InMemorySaver())
    session = f"eval-{scenario['id']}-{run}-{int(time.time())}"
    replies, state = [], {"messages": []}
    for turn in scenario["turns"]:
        config = turn_config(session, turn["mode"], turn.get("debug"))
        state = agent.invoke({"messages": [human(turn["text"], turn["mode"])]}, config)
        replies.append(text_of(state["messages"][-1]))
    calls, sources = calls_and_sources(state["messages"])
    return {"scenario": scenario["id"], "run": run, "calls": calls, "log": data.session_log(session),
            "replies": replies, "sources": sources}


def main() -> None:
    """Run every scenario RUNS times and write runs/<timestamp>.jsonl."""
    (HERE / "runs").mkdir(exist_ok=True)
    path = HERE / "runs" / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    with path.open("w") as out:
        for scenario in load_scenarios():
            for run in range(RUNS):
                row = run_scenario(scenario, run)
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(scenario["id"], run, [call["name"] for call in row["calls"]])
    print("wrote", path)


if __name__ == "__main__":
    main()
