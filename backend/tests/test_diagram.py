"""Tests that the README's agent diagram matches the compiled graph."""
from pathlib import Path

from app.diagram import mermaid

README = Path(__file__).resolve().parents[2] / "README.md"


def test_the_readme_diagram_matches_the_graph():
    assert mermaid() in README.read_text(), "README diagram is stale: paste in the output of python -m app.diagram"
