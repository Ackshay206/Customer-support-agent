"""Tests for the shared helpers: reading Gemini content blocks, pricing calls, events and trace rows."""
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from app import config
from app.util import cost_of, emit, messages_for_trace, text_of


def test_text_of_keeps_text_blocks_and_skips_thinking_and_tool_blocks():
    msg = AIMessage(content=[{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "Hi "},
                             {"type": "tool_use", "id": "1", "name": "x", "input": {}}, {"type": "text", "text": "there"}])
    assert text_of(msg) == "Hi there"


def test_text_of_returns_plain_strings():
    assert text_of(AIMessage(content="hello")) == "hello"


def test_cost_of_prices_per_million_tokens_and_ignores_the_provider_prefix(monkeypatch):
    monkeypatch.setattr(config, "PRICES", {"m": (1.0, 2.0)})
    usage = {"input_tokens": 1_000_000, "output_tokens": 500_000}
    assert cost_of("google_genai:m", usage) == 2.0


def test_cost_of_an_unknown_model_or_missing_usage_is_zero():
    assert cost_of("nope", {"input_tokens": 5, "output_tokens": 5}) == 0.0
    assert cost_of("m", None) == 0.0


def test_emit_outside_a_graph_does_nothing():
    emit({"type": "step"})   # must not raise


def test_emit_in_a_runnable_outside_a_graph_does_nothing():
    # A tool invoked on its own (tests, evals) runs with a config but without a graph's stream writer.
    RunnableLambda(lambda _: emit({"type": "step"})).invoke(None, config={"configurable": {}})


def test_messages_for_trace_lists_role_text_and_tool_calls():
    msgs = [HumanMessage("hi"), AIMessage(content="", tool_calls=[{"name": "verify_identity", "args": {}, "id": "c1"}])]
    assert messages_for_trace(msgs) == [{"role": "human", "content": "hi"},
                                        {"role": "ai", "content": "", "tool_calls": ["verify_identity"]}]
