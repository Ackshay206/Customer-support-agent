"""Tests for call_model: retries, the daily-quota shortcut, fallback and the fail_model switch."""
import pytest
from langchain_core.messages import HumanMessage

from app import config, models
from tests.fakes import BrokenModel, FakeModel, ai

MESSAGES = [HumanMessage(content="hi")]


@pytest.fixture
def sleeps(monkeypatch):
    delays = []
    monkeypatch.setattr(models.time, "sleep", delays.append)
    return delays


@pytest.fixture
def events(monkeypatch):
    collected = []
    monkeypatch.setattr(models, "emit", collected.append)
    return collected


def test_call_model_returns_the_primary_reply(sleeps, events):
    primary, fallback = FakeModel(responses=[ai("primary")]), FakeModel(responses=[ai("fallback")])
    reply = models.call_model([("a", primary), ("b", fallback)], MESSAGES, "test")
    assert reply.content == "primary"
    assert sleeps == []


def test_call_model_retries_with_backoff_then_falls_back(sleeps, events):
    primary, fallback = BrokenModel("503 unavailable"), FakeModel(responses=[ai("fallback")])
    reply = models.call_model([("a", primary), ("b", fallback)], MESSAGES, "test")
    assert reply.content == "fallback"
    assert sleeps == [1, 2]
    assert primary.calls == 3


def test_a_daily_quota_error_skips_retries(sleeps, events):
    primary = BrokenModel("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel")
    fallback = FakeModel(responses=[ai("fallback")])
    reply = models.call_model([("a", primary), ("b", fallback)], MESSAGES, "test")
    assert reply.content == "fallback"
    assert sleeps == []
    assert primary.calls == 1


def test_a_timeout_skips_retries_and_goes_to_the_fallback(sleeps, events):
    primary, fallback = BrokenModel("Request timed out."), FakeModel(responses=[ai("fallback")])
    reply = models.call_model([("a", primary), ("b", fallback)], MESSAGES, "test")
    assert reply.content == "fallback"
    assert sleeps == []
    assert primary.calls == 1


class SlowCall(TimeoutError):
    """A TimeoutError subclass whose name doesn't say so."""


class ReadTimeout(Exception):
    """Named like httpx's ReadTimeout, which is not a TimeoutError subclass."""


@pytest.mark.parametrize("error, expected", [
    (TimeoutError(), True),
    (SlowCall(), True),
    (ReadTimeout("read"), True),
    (RuntimeError("Request timed out."), True),
    (RuntimeError("TIMEOUT waiting for the server"), True),
    (RuntimeError("504 Deadline Exceeded"), True),
    (RuntimeError("503 unavailable"), False),
    (RuntimeError("429 RESOURCE_EXHAUSTED per minute"), False),
])
def test_is_timeout_cases(error, expected):
    assert models.is_timeout(error) is expected


def test_both_models_failing_returns_none(sleeps, events):
    both = [("a", BrokenModel("503")), ("b", BrokenModel("503"))]
    assert models.call_model(both, MESSAGES, "test") is None


def test_fail_model_primary_uses_the_fallback(sleeps, events):
    primary, fallback = BrokenModel("never called"), FakeModel(responses=[ai("fallback")])
    config_ = {"configurable": {"fail_model": "primary"}}
    reply = models.call_model([("a", primary), ("b", fallback)], MESSAGES, "test", config_)
    assert reply.content == "fallback"
    assert primary.calls == 0
    assert events[0]["error"] == "switched off by the debug switch"


def test_fail_model_all_returns_none(sleeps, events):
    both = [("a", FakeModel(responses=[ai("x")])), ("b", FakeModel(responses=[ai("y")]))]
    config_ = {"configurable": {"fail_model": "all"}}
    assert models.call_model(both, MESSAGES, "test", config_) is None


def test_each_attempt_emits_a_trace(sleeps, events):
    class FlakyModel(FakeModel):
        failed: bool = False

        def _generate(self, *args, **kwargs):
            if not self.failed:
                self.failed = True
                raise RuntimeError("503")
            return super()._generate(*args, **kwargs)

    models.call_model([("a", FlakyModel(responses=[ai("ok")]))], MESSAGES, "test")
    assert [event["status"] for event in events] == ["failed", "ok"]
    assert events[1]["input_tokens"] == 10


def test_is_daily_quota_needs_both_markers():
    assert models.is_daily_quota(RuntimeError("429 RESOURCE_EXHAUSTED PerDay"))
    assert not models.is_daily_quota(RuntimeError("429 RESOURCE_EXHAUSTED per minute"))


def test_load_models_builds_both_with_sdk_retries_off(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    models.load_models.cache_clear()
    try:
        loaded = models.load_models()
        assert [name for name, _ in loaded] == [config.MODEL, config.FALLBACK_MODEL]
        assert all(model.max_retries == 0 for _, model in loaded)
    finally:
        models.load_models.cache_clear()
