"""Fake chat models for tests: scripted replies and a model that always fails.

FakeMessagesListChatModel has no _stream, so inside a graph run it returns whole messages and
keeps their tool_calls (the generic fake streams, and streaming drops them).
"""
from itertools import count

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

# Shared by every ai() call, so no two scripted tool calls get the same id (steps are keyed by id).
CALL_NUMBERS = count(1)


class FakeModel(FakeMessagesListChatModel):
    """Replies with copies of the given messages in order, cycling; tool binding is a no-op."""

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, *args, **kwargs):
        result = super()._generate(*args, **kwargs)
        # langchain stamps a run id on the reply object. Without a copy the scripted message keeps
        # that id, so replaying it would replace the earlier reply in the graph state, not append.
        result.generations[0].message = result.generations[0].message.model_copy()
        return result


class BrokenModel(FakeModel):
    """Raises RuntimeError(error) on every call and counts the calls."""

    error: str = ""
    calls: int = 0

    def __init__(self, error: str):
        super().__init__(responses=[], error=error)

    def _generate(self, *args, **kwargs):
        self.calls += 1
        raise RuntimeError(self.error)


def ai(text: str = "", calls: list[tuple[str, dict]] = ()) -> AIMessage:
    """An AI message with tool calls (ids c1, c2, ..., never reused) and usage of 10 in / 5 out."""
    tool_calls = [
        {"name": name, "args": args, "id": f"c{next(CALL_NUMBERS)}", "type": "tool_call"}
        for name, args in calls
    ]
    usage = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    return AIMessage(content=text, tool_calls=tool_calls, usage_metadata=usage)
