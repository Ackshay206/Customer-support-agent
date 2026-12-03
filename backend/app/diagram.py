"""The agent graph as a Mermaid diagram, drawn from the compiled graph: python -m app.diagram

tests/test_diagram.py fails when the README's copy no longer matches the graph.
"""
from app.agent import build_agent

NAMES = {"__start__": "START", "__end__": "END"}
# Edges are listed in the order a turn flows through the nodes; any new node goes last.
FLOW = ["__start__", "screen", "assistant", "guard", "tools", "review"]
# What each router choice means; the edges themselves always come from the graph.
LABELS = {
    ("screen", "__end__"): "injection",
    ("screen", "assistant"): "ordinary message",
    ("assistant", "review"): "no tool calls",
    ("assistant", "guard"): "identity or account tool",
    ("assistant", "tools"): "other tools",
    ("guard", "tools"): "allowed",
    ("guard", "assistant"): "refused",
}


def mermaid() -> str:
    """The graph's edges as Mermaid; a dashed arrow is a router's choice, a solid one always runs."""
    graph = build_agent([]).get_graph()  # drawing never calls a model, so none is needed
    lines = ["graph TD", "    START([START])", "    END([END])"]
    for edge in sorted(graph.edges, key=lambda e: FLOW.index(e.source) if e.source in FLOW else len(FLOW)):
        label = LABELS.get((edge.source, edge.target))
        arrow = (f"-. {label} .->" if label else "-.->") if edge.conditional else "-->"
        lines.append(f"    {NAMES.get(edge.source, edge.source)} {arrow} {NAMES.get(edge.target, edge.target)}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(mermaid())
