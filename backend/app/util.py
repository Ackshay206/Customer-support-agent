"""Small helpers shared by the agent: reading replies, pricing calls, streaming events.

    model reply --text_of--> plain text
    usage dict  --cost_of--> USD
    any node    --emit-----> the graph's custom stream (no-op outside a graph)
"""
from langchain_core.messages import BaseMessage
from langgraph.config import get_stream_writer

from app import config


def text_of(message: BaseMessage | str | list) -> str:
    """The text of a model reply.

    Newer Gemini models return .content as a list of content blocks rather
    than a string, so anything that treats .content as text breaks on them.
    Everything in this project that reads a reply goes through here.
    """
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)


def cost_of(model_name: str, usage: dict | None) -> float:
    """USD for one call, or 0.0 when the model has no price or there is no usage."""
    name = model_name.split(":")[-1]
    if usage is None or name not in config.PRICES:
        return 0.0
    price_in, price_out = config.PRICES[name]
    tokens_in = usage.get("input_tokens", 0)
    tokens_out = usage.get("output_tokens", 0)
    return (tokens_in * price_in + tokens_out * price_out) / 1_000_000


def emit(event: dict) -> None:
    """Send an event to the graph's custom stream; does nothing outside a graph."""
    # RuntimeError outside any runnable; KeyError in a runnable that isn't a graph run, such as a
    # tool invoked on its own by a test or an eval.
    try:
        writer = get_stream_writer()
    except (RuntimeError, KeyError):
        return
    writer(event)


def messages_for_trace(messages: list) -> list[dict]:
    """Each message as a plain dict with role, text and (for AI messages) tool call names."""
    rows = []
    for message in messages:
        row = {"role": message.type, "content": text_of(message)}
        if message.type == "ai" and message.tool_calls:
            row["tool_calls"] = [call["name"] for call in message.tool_calls]
        rows.append(row)
    return rows
