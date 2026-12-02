"""Calling the language models: retries, the fallback model and the debug switch.

    call_model --> primary --ok--> reply
                     | fails
                     +-- per-minute / 5xx: wait 1s, 2s, retry (LLM_TRIES in all)
                     +-- per-day quota or timeout: no retry, go straight on
                     v
                  fallback (another provider) --ok--> reply
                     | fails
                     v
                   None  (the caller answers with FALLBACK_MESSAGE)

A per-minute limit clears by itself, so waiting and retrying works. A per-day limit won't clear
before tomorrow, so retrying only adds delay and we switch provider at once. A timeout is treated
the same way: three LLM_TIMEOUT (20 s) attempts would keep a voice user waiting a minute before the
fallback is even tried. SDK retries are off (max_retries=0), so every retry is ours and each attempt
shows up in the trace.
"""
import time
from functools import cache
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable, RunnableConfig

from app import config
from app.util import cost_of, emit, messages_for_trace, text_of

SWITCHED_OFF = "switched off by the debug switch"


@cache
def load_models() -> list[tuple[str, BaseChatModel]]:
    """The primary and fallback models as (name, model) pairs, built once."""
    names = [config.MODEL, config.FALLBACK_MODEL]
    return [(name, init_chat_model(name, timeout=config.LLM_TIMEOUT, max_retries=0)) for name in names]


def is_daily_quota(error: Exception) -> bool:
    """True when the error is a per-day quota, which waiting won't clear."""
    text = str(error)
    return ("RESOURCE_EXHAUSTED" in text or "429" in text) and "PerDay" in text


def is_timeout(error: Exception) -> bool:
    """True when the call ran out of time, which a retry would only repeat."""
    if isinstance(error, TimeoutError) or "timeout" in type(error).__name__.lower():
        return True
    text = str(error).lower()
    return any(marker in text for marker in ("timed out", "timeout", "deadline exceeded"))


def is_switched_off(index: int, config_: RunnableConfig | None) -> bool:
    """True when the fail_model debug switch turns this model (0 = primary) off."""
    setting = ((config_ or {}).get("configurable") or {}).get("fail_model")
    return setting == "all" or (setting == "primary" and index == 0)


def trace_attempt(
    label: str, name: str, attempt: int, started: float, messages: list, result: Any,
    error: Exception | str | None,
) -> dict:
    """The llm trace event for one attempt; result is None when the attempt failed."""
    raw = result["raw"] if isinstance(result, dict) else result
    usage = getattr(raw, "usage_metadata", None) or {}
    return {
        "type": "trace",
        "kind": "llm",
        "label": label,
        "model": name,
        "status": "failed" if error else "ok",
        "attempt": attempt,
        "ms": int((time.monotonic() - started) * 1000),
        "prompt": messages_for_trace(messages),
        "output": text_of(raw) if raw is not None else "",
        "tool_calls": [call["name"] for call in getattr(raw, "tool_calls", None) or []],
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "cost": cost_of(name, usage),
        "error": str(error)[:300] if error else None,
    }


def try_model(name: str, model: Runnable, messages: list, label: str) -> Any | None:
    """The first good reply from one model within LLM_TRIES attempts, or None."""
    for attempt in range(1, config.LLM_TRIES + 1):
        started = time.monotonic()
        try:
            result = model.invoke(messages)
        except Exception as error:  # the boundary: any provider failure becomes a trace, not a crash
            emit(trace_attempt(label, name, attempt, started, messages, None, error))
            if is_daily_quota(error) or is_timeout(error) or attempt == config.LLM_TRIES:
                return None
            time.sleep(config.RETRY_BASE * 2 ** (attempt - 1))
        else:
            emit(trace_attempt(label, name, attempt, started, messages, result, None))
            return result
    return None


def call_model(
    models: list[tuple[str, Runnable]], messages: list, label: str, config: RunnableConfig | None = None
) -> Any | None:
    """The first successful reply from the models in order, or None when all failed or are switched off."""
    for index, (name, model) in enumerate(models):
        if is_switched_off(index, config):
            emit(trace_attempt(label, name, 1, time.monotonic(), messages, None, SWITCHED_OFF))
            continue
        result = try_model(name, model, messages, label)
        if result is not None:
            return result
    return None
