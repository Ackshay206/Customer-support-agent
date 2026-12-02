"""Tests for the settings: blank env vars copied from .env.example still give the default models."""
import importlib

from app import config


def test_blank_model_env_vars_fall_back_to_the_defaults(monkeypatch):
    monkeypatch.setenv("MODEL", "")
    monkeypatch.setenv("FALLBACK_MODEL", "")
    importlib.reload(config)
    assert config.MODEL == "google_genai:gemini-3.5-flash-lite"
    assert config.FALLBACK_MODEL == "openai:gpt-4.1-mini"
    monkeypatch.undo()
    importlib.reload(config)
